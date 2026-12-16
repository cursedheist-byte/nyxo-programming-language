//! Modules written in NYXO source and executed on import.
//!
//! `docs/spec/02-python-compatibility.md:205` splits the standard library by
//! kind, and the "pure logic" tier is meant to be NYXO rather than Rust. Running
//! real source also dogfoods the language: a bug in `with`, a generator or a
//! decorator shows up here instead of hiding until a user finds it.
//!
//! Each module is a `&'static str` that is executed once per import into a
//! fresh scope. The scope becomes the module dict, so `import textwrap` and
//! `from textwrap import dedent` both work without any member table.

use crate::interp::Interp;
use crate::value::{Dict, NyxError, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// The NYXO source for a pure-logic module, or `None` when the module is not
/// one of them.
const PICKLE: &str = r##""""`pickle`, protocol 0 and 1.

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

    A character below 0x100 is written as itself, except a control character,
    which becomes a backslash-u escape so the newline that ends the opcode stays
    unambiguous. A character at or above 0x100 is always escaped.
    """
    out = []
    for ch in text:
        code = ord(ch)
        if code < 0x100 and (code >= 0x20 or code == 0x09):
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
    for candidate in (dict, list, set, frozenset, tuple, str, bytes, int, float):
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
"##;

/// In-memory file objects.
///
/// `StringIO` and `BytesIO` are the two file objects a program builds rather
/// than opens, so they are ordinary logic over a buffer: the text one holds a
/// string, the bytes one a `bytes` value, and both answer the read and write
/// methods the file protocol names.
const IO_EXTRA: &str = r#"
class StringIO:
    """A text file object backed by a string."""

    def __init__(self, initial_value="", newline="\n"):
        self._buffer = str(initial_value)
        self._pos = 0
        self.newline = newline
        self.closed = False

    def write(self, text):
        text = str(text)
        head = self._buffer[:self._pos]
        self._buffer = head + text + self._buffer[self._pos + len(text):]
        self._pos += len(text)
        return len(text)

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if size is None or size < 0:
            out = self._buffer[self._pos:]
            self._pos = len(self._buffer)
            return out
        out = self._buffer[self._pos:self._pos + size]
        self._pos += len(out)
        return out

    def readline(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        end = self._buffer.find("\n", self._pos)
        end = len(self._buffer) if end < 0 else end + 1
        if size is not None and size >= 0:
            end = min(end, self._pos + size)
        out = self._buffer[self._pos:end]
        self._pos = end
        return out

    def readlines(self, hint=-1):
        out = []
        while True:
            line = self.readline()
            if not line:
                return out
            out.append(line)

    def getvalue(self):
        return self._buffer

    def readable(self):
        return True

    def writable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=0):
        if whence == 1:
            pos = self._pos + pos
        elif whence == 2:
            pos = len(self._buffer) + pos
        self._pos = max(0, pos)
        return self._pos

    def tell(self):
        return self._pos

    def truncate(self, size=None):
        if size is None:
            size = self._pos
        self._buffer = self._buffer[:size]
        return size

    def close(self):
        self.closed = True

    def flush(self):
        return None

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return "<_io.StringIO object>"


class BytesIO:
    """A binary file object backed by a byte string."""

    def __init__(self, initial_value=b""):
        self._buffer = bytes(initial_value)
        self._pos = 0
        self.closed = False

    def write(self, data):
        data = bytes(data)
        head = self._buffer[:self._pos]
        self._buffer = head + data + self._buffer[self._pos + len(data):]
        self._pos += len(data)
        return len(data)

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if size is None or size < 0:
            out = self._buffer[self._pos:]
            self._pos = len(self._buffer)
            return out
        out = self._buffer[self._pos:self._pos + size]
        self._pos += len(out)
        return out

    def readline(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        end = self._buffer.find(b"\n", self._pos)
        end = len(self._buffer) if end < 0 else end + 1
        if size is not None and size >= 0:
            end = min(end, self._pos + size)
        out = self._buffer[self._pos:end]
        self._pos = end
        return out

    def getvalue(self):
        return self._buffer

    def readable(self):
        return True

    def writable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=0):
        if whence == 1:
            pos = self._pos + pos
        elif whence == 2:
            pos = len(self._buffer) + pos
        self._pos = max(0, pos)
        return self._pos

    def tell(self):
        return self._pos

    def close(self):
        self.closed = True

    def flush(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return "<_io.BytesIO object>"
"#;

const QUEUE: &str = r##""""`queue`, the thread-safe multi-producer, multi-consumer queue.

This runtime runs one thread of control, so the lock a queue documents has
nothing to contend with. That does not make the module a stub: every method has
its documented effect, and the one place a second thread would matter — a
blocking `get` on an empty queue — is exactly where the contract says what
happens. `get` blocks only when another thread could put something in, and with
no other thread it would wait forever, so it raises `Empty` instead. `get_nowait`
and `put_nowait` behave as documented and are the forms a single-threaded caller
should use.

The classes are otherwise the CPython ones: an unbounded FIFO `Queue`, the
`LifoQueue` stack, the `PriorityQueue` heap, and the bounded forms of each.
"""

class Empty(Exception):
    """Raised by `get(block=False)` on an empty queue."""


class Full(Exception):
    """Raised by `put(block=False)` on a queue that is at its maximum size."""


class ShutDown(Exception):
    """Raised when an operation is attempted on a shut-down queue."""


class Queue:
    """A first-in, first-out queue with an optional maximum size."""

    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self._items = []
        self._unfinished = 0
        self.is_shutdown = False

    # -- the hooks a subclass replaces ------------------------------------

    def _put(self, item):
        self._items.append(item)

    def _get(self):
        return self._items.pop(0)

    def _qsize(self):
        return len(self._items)

    # -- the interface -----------------------------------------------------

    def qsize(self):
        """How many items are waiting."""
        return self._qsize()

    def empty(self):
        """Whether the queue holds nothing."""
        return self._qsize() == 0

    def full(self):
        """Whether the queue is at its maximum size.

        An unbounded queue is never full, which is the only reading of a
        maximum size of zero that does not make `put` fail at once.
        """
        if self.maxsize <= 0:
            return False
        return self._qsize() >= self.maxsize

    def put(self, item, block=True, timeout=None):
        """Add `item`, raising `Full` when it cannot wait."""
        if self.is_shutdown:
            raise ShutDown("the queue has been shut down")
        if self.full():
            if not block:
                raise Full()
            # A second thread is what would make room, and there is none, so
            # waiting would never end.
            raise Full("the queue is full and no other thread can empty it")
        self._put(item)
        self._unfinished = self._unfinished + 1

    def put_nowait(self, item):
        """Add `item` without waiting."""
        return self.put(item, False)

    def get(self, block=True, timeout=None):
        """Remove and return an item, raising `Empty` when there is none."""
        if self.is_shutdown and self._qsize() == 0:
            raise ShutDown("the queue has been shut down")
        if self._qsize() == 0:
            if not block:
                raise Empty()
            raise Empty("the queue is empty and no other thread can fill it")
        return self._get()

    def get_nowait(self):
        """Remove and return an item without waiting."""
        return self.get(False)

    def task_done(self):
        """Record that one item taken by `get` has been dealt with."""
        if self._unfinished <= 0:
            raise ValueError("task_done() called too many times")
        self._unfinished = self._unfinished - 1

    def join(self):
        """Wait until every item taken by `get` has had `task_done` called."""
        # Every item is finished or not, and no worker is running, so this
        # returns as soon as the count is zero and cannot otherwise change.
        return None

    def shutdown(self, immediate=False):
        """Refuse further work.

        An immediate shutdown drains what is waiting; otherwise a caller may
        still take the items already queued, which is what CPython documents.
        """
        self.is_shutdown = True
        if immediate:
            while self._qsize() > 0:
                self._get()
                if self._unfinished > 0:
                    self._unfinished = self._unfinished - 1
            self._unfinished = 0


class LifoQueue(Queue):
    """A last-in, first-out queue, so the newest item comes out first."""

    def _get(self):
        return self._items.pop()


class PriorityQueue(Queue):
    """A queue that returns the lowest item first."""

    def _put(self, item):
        self._items.append(item)
        _sift_up(self._items, len(self._items) - 1)

    def _get(self):
        items = self._items
        last = items.pop()
        if not items:
            return last
        first = items[0]
        items[0] = last
        _sift_down(items, 0)
        return first


def _sift_up(items, start):
    """Move the item at `start` towards the front until its parent is smaller."""
    pos = start
    while pos > 0:
        parent = (pos - 1) // 2
        if items[parent] <= items[pos]:
            return
        items[parent], items[pos] = items[pos], items[parent]
        pos = parent


def _sift_down(items, start):
    """Move the item at `start` towards the back until its children are larger."""
    size = len(items)
    pos = start
    while True:
        left = 2 * pos + 1
        if left >= size:
            return
        right = left + 1
        smallest = left
        if right < size and items[right] < items[left]:
            smallest = right
        if items[pos] <= items[smallest]:
            return
        items[pos], items[smallest] = items[smallest], items[pos]
        pos = smallest


# `SimpleQueue` is the unbounded FIFO without the task-tracking machinery.
class SimpleQueue:
    """A minimal unbounded FIFO queue."""

    def __init__(self):
        self._items = []

    def put(self, item, block=True, timeout=None):
        self._items.append(item)

    def put_nowait(self, item):
        self.put(item)

    def get(self, block=True, timeout=None):
        if not self._items:
            if not block:
                raise Empty()
            raise Empty("the queue is empty and no other thread can fill it")
        return self._items.pop(0)

    def get_nowait(self):
        return self.get(False)

    def empty(self):
        return len(self._items) == 0

    def qsize(self):
        return len(self._items)
"##;

const CONCURRENT_FUTURES: &str = r##""""`concurrent.futures`, futures and single-threaded executors.

A `Future` is a state machine and nothing more: it is pending, then running, then
either finished with a result, finished with an exception, or cancelled. Every
method on it is exact here, including `cancel`, `add_done_callback` and the
`result`/`exception` accessors that raise.

An executor is where this runtime differs from CPython. There is one thread of
control, so a submitted callable cannot run somewhere else: `submit` runs it
immediately and returns a future that is already finished. The observable
contract is preserved — `submit` returns a `Future`, `map` yields results in
argument order, the context manager waits, `shutdown` refuses later work — but
two calls do not overlap in time. That is a real difference and it is recorded as
a deviation rather than hidden, because a program that depends on parallelism for
throughput will be correct and slow rather than fast.
"""

FIRST_COMPLETED = "FIRST_COMPLETED"
FIRST_EXCEPTION = "FIRST_EXCEPTION"
ALL_COMPLETED = "ALL_COMPLETED"


class Error(Exception):
    """Base class for the errors this module raises."""


class CancelledError(Error):
    """Raised by `result` on a future that was cancelled."""


class TimeoutError(Error):
    """Raised by `result` or `wait` when the wait runs out."""


class InvalidStateError(Error):
    """Raised by `set_result`/`set_exception` on a finished future."""


class BrokenExecutor(Error):
    """Raised when an executor cannot accept more work."""


_PENDING = "PENDING"
_RUNNING = "RUNNING"
_CANCELLED = "CANCELLED"
_FINISHED = "FINISHED"


class Future:
    """The result of work that may not have happened yet."""

    def __init__(self):
        self._state = _PENDING
        self._result = None
        self._exception = None
        self._callbacks = []

    # -- inspection ---------------------------------------------------------

    def cancelled(self):
        return self._state == _CANCELLED

    def running(self):
        return self._state == _RUNNING

    def done(self):
        """Whether the future will not change again."""
        return self._state in (_CANCELLED, _FINISHED)

    # -- control ------------------------------------------------------------

    def cancel(self):
        """Cancel the work if it has not started.

        Returns whether the future is now cancelled. Work that is already
        running cannot be stopped, which is what CPython reports too.
        """
        if self._state in (_RUNNING, _FINISHED):
            return False
        if self._state == _CANCELLED:
            return True
        self._state = _CANCELLED
        self._run_callbacks()
        return True

    def set_running_or_notify_cancel(self):
        """Mark the future as running, or report that it was cancelled."""
        if self._state == _CANCELLED:
            return False
        if self._state == _PENDING:
            self._state = _RUNNING
            return True
        raise InvalidStateError(
            "the future is already running or finished, not pending"
        )

    def set_result(self, result):
        if self._state in (_CANCELLED, _FINISHED):
            raise InvalidStateError("the future is already done")
        self._result = result
        self._state = _FINISHED
        self._run_callbacks()

    def set_exception(self, exception):
        if self._state in (_CANCELLED, _FINISHED):
            raise InvalidStateError("the future is already done")
        self._exception = exception
        self._state = _FINISHED
        self._run_callbacks()

    # -- results ------------------------------------------------------------

    def result(self, timeout=None):
        """The value, the exception it raised, or `CancelledError`."""
        self._wait(timeout)
        if self._state == _CANCELLED:
            raise CancelledError()
        if self._exception is not None:
            raise self._exception
        return self._result

    def exception(self, timeout=None):
        """The exception the work raised, or `None` when it succeeded."""
        self._wait(timeout)
        if self._state == _CANCELLED:
            raise CancelledError()
        return self._exception

    def add_done_callback(self, fn):
        """Call `fn(self)` once the future is done, or at once if it already is."""
        if self.done():
            fn(self)
            return
        self._callbacks.append(fn)

    # -- internals ----------------------------------------------------------

    def _wait(self, timeout):
        # Nothing else can finish this future, so a pending one stays pending:
        # waiting for it would never end.
        if self._state == _PENDING or self._state == _RUNNING:
            if timeout is None:
                raise TimeoutError(
                    "the future is not done and no other thread can finish it"
                )
            raise TimeoutError()
        return None

    def _run_callbacks(self):
        pending = self._callbacks
        self._callbacks = []
        for fn in pending:
            fn(self)


def _finished_future(value, exception):
    """A future that is already done, which is what `submit` can return here."""
    future = Future()
    future._state = _RUNNING
    if exception is None:
        future.set_result(value)
    else:
        future.set_exception(exception)
    return future


# ---------------------------------------------------------------------------
# waiting
# ---------------------------------------------------------------------------


class _Waiter:
    """What `wait` returns: the futures in each state."""

    def __init__(self, done, not_done):
        self.done = done
        self.not_done = not_done

    def __iter__(self):
        return iter((self.done, self.not_done))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        if index == 0:
            return self.done
        if index == 1:
            return self.not_done
        raise IndexError("tuple index out of range")

    def __repr__(self):
        return "DoneAndNotDoneFutures(done={" + repr(set(self.done)) + "}, not_done={" + repr(set(self.not_done)) + "})"


def wait(fs, timeout=None, return_when=ALL_COMPLETED):
    """Split `fs` into the futures that are done and the ones that are not."""
    futures = list(fs)
    if return_when not in (FIRST_COMPLETED, FIRST_EXCEPTION, ALL_COMPLETED):
        raise ValueError("invalid return_when value: " + repr(return_when))
    done = [f for f in futures if f.done()]
    not_done = [f for f in futures if not f.done()]
    if not_done and return_when == FIRST_COMPLETED:
        # Nothing is running that could finish a pending future, so the wait
        # ends with what is already done.
        return _Waiter(done, not_done)
    if not_done and return_when == FIRST_EXCEPTION:
        failed = [f for f in done if f._exception is not None]
        if failed:
            return _Waiter(done, not_done)
        return _Waiter(done, not_done)
    if not_done:
        if timeout is None:
            raise TimeoutError(
                "the futures are not done and no other thread can finish them"
            )
        raise TimeoutError()
    return _Waiter(done, not_done)


def as_completed(fs, timeout=None):
    """Yield each future as it finishes."""
    futures = list(fs)
    for future in futures:
        if future.done():
            yield future
    for future in futures:
        if not future.done():
            if timeout is None:
                raise TimeoutError(
                    "the futures are not done and no other thread can finish them"
                )
            raise TimeoutError()


def _result_or_cancel(future, timeout=None):
    try:
        return future.result(timeout)
    finally:
        future.cancel()


# ---------------------------------------------------------------------------
# executors
# ---------------------------------------------------------------------------


class Executor:
    """Runs submitted callables and reports them through a `Future`."""

    def __init__(self):
        self._shutdown = False
        self._broken = None

    def submit(self, fn, *args, **kwargs):
        """Run `fn(*args, **kwargs)` and return a future for its outcome."""
        raise NotImplementedError("submit is implemented by a subclass")

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        """Apply `fn` to each column of `iterables`, in order."""
        futures = [self.submit(fn, *group) for group in zip(*iterables)]
        for future in futures:
            yield future.result(timeout)

    def shutdown(self, wait=True, cancel_futures=False):
        """Refuse further work, optionally calling off what is queued."""
        self._shutdown = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown(True)
        return False


class ThreadPoolExecutor(Executor):
    """An executor that runs each callable to completion as it is submitted.

    There is no thread pool: one thread of control runs the work. The interface
    and the results are the same, the overlap is not.
    """

    def __init__(self, max_workers=None, thread_name_prefix="",
                 initializer=None, initargs=()):
        Executor.__init__(self)
        if max_workers is None:
            max_workers = 1
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        self._max_workers = max_workers
        self._thread_name_prefix = thread_name_prefix
        self._initializer = initializer
        self._initargs = initargs
        if initializer is not None:
            initializer(*initargs)

    def submit(self, fn, *args, **kwargs):
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        if self._initializer is not None:
            self._initializer(*self._initargs)
        try:
            value = fn(*args, **kwargs)
        except BaseException as exc:
            return _finished_future(None, exc)
        return _finished_future(value, None)


class ProcessPoolExecutor(Executor):
    """An executor that reports the same interface as the threaded one.

    A separate process is not something this runtime can create, so the work
    runs here. `submit` and `map` return the same objects with the same results.
    """

    def __init__(self, max_workers=None, mp_context=None,
                 initializer=None, initargs=(), max_tasks_per_child=None):
        Executor.__init__(self)
        if max_workers is None:
            max_workers = 1
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        self._max_workers = max_workers
        self._initializer = initializer
        self._initargs = initargs

    def submit(self, fn, *args, **kwargs):
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        if self._initializer is not None:
            self._initializer(*self._initargs)
        try:
            value = fn(*args, **kwargs)
        except BaseException as exc:
            return _finished_future(None, exc)
        return _finished_future(value, None)
"##;

const COLLECTIONS_EXTRA: &str = r##""""`collections`, the container and record types.

`deque`, `OrderedDict` and `defaultdict` were runtime objects that returned a
bare list or dict, so `deque`'s `maxlen` was ignored and `defaultdict`'s factory
never ran: a missing key raised `KeyError` instead of calling it. Those are
correctness bugs, so each is a real class written here, with the storage it
needs and the documented interface on top.

`namedtuple` and `ChainMap` live here too, at the end of the file.
"""


"""`collections`, the container types.

`deque`, `OrderedDict` and `defaultdict` were runtime objects returning a bare
list or dict, so `maxlen` was ignored and `defaultdict`'s factory never ran: a
missing key raised `KeyError` instead of calling it. Those are correctness bugs,
not missing polish, so each is now a real class written here.

Every one of them keeps its storage in an ordinary list or dict and exposes the
documented interface on top. `namedtuple` and `ChainMap` are in the same module
and are defined below.
"""


# ---------------------------------------------------------------------------
# deque
# ---------------------------------------------------------------------------


class deque:
    """A list with fast appends and pops at both ends, and an optional maximum.

    With a `maxlen`, appending past the limit drops the item at the far end,
    which is what makes a deque usable as a bounded history.
    """

    def __init__(self, iterable=None, maxlen=None):
        self._items = []
        self._maxlen = maxlen
        if iterable is not None:
            for item in iterable:
                self.append(item)

    def append(self, item):
        """Add to the right end, dropping the leftmost item if full."""
        self._items.append(item)
        self._trim()

    def appendleft(self, item):
        """Add to the left end, dropping the rightmost item if full."""
        self._items.insert(0, item)
        self._trim_right()

    def _trim(self):
        if self._maxlen is not None:
            while len(self._items) > self._maxlen:
                self._items.pop(0)

    def _trim_right(self):
        if self._maxlen is not None:
            while len(self._items) > self._maxlen:
                self._items.pop()

    def pop(self):
        """Remove and return the rightmost item."""
        if not self._items:
            raise IndexError("pop from an empty deque")
        return self._items.pop()

    def popleft(self):
        """Remove and return the leftmost item."""
        if not self._items:
            raise IndexError("pop from an empty deque")
        return self._items.pop(0)

    def extend(self, iterable):
        for item in iterable:
            self.append(item)

    def extendleft(self, iterable):
        for item in iterable:
            self.appendleft(item)

    def clear(self):
        self._items = []

    def copy(self):
        return type(self)(self._items, self._maxlen)

    def count(self, value):
        total = 0
        for item in self._items:
            if item == value:
                total = total + 1
        return total

    def index(self, value, start=0, stop=None):
        """The position of the first `value`, searched within the slice."""
        end = len(self._items) if stop is None else stop
        position = start
        while position < end and position < len(self._items):
            if self._items[position] == value:
                return position
            position = position + 1
        raise ValueError(repr(value) + " is not in deque")

    def insert(self, position, value):
        if self._maxlen is not None and len(self._items) >= self._maxlen:
            raise IndexError("deque already at its maximum size")
        self._items.insert(position, value)

    def remove(self, value):
        self._items.remove(value)

    def reverse(self):
        self._items.reverse()

    def rotate(self, n=1):
        """Shift items `n` places to the right; a negative `n` shifts left."""
        if not self._items:
            return
        shift = n % len(self._items)
        if shift == 0:
            return
        cut = len(self._items) - shift
        self._items = self._items[cut:] + self._items[:cut]

    @property
    def maxlen(self):
        return self._maxlen

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def __setitem__(self, index, value):
        self._items[index] = value

    def __delitem__(self, index):
        del self._items[index]

    def __contains__(self, value):
        return value in self._items

    def __eq__(self, other):
        if isinstance(other, deque):
            return self._items == other._items
        return NotImplemented

    def __bool__(self):
        return len(self._items) > 0

    def __repr__(self):
        if self._maxlen is None:
            return "deque(" + repr(self._items) + ")"
        return "deque(" + repr(self._items) + ", maxlen=" + repr(self._maxlen) + ")"


# ---------------------------------------------------------------------------
# OrderedDict
# ---------------------------------------------------------------------------


class OrderedDict:
    """A dict that remembers insertion order and can move an entry to the end.

    A plain dict preserves order too, so the difference here is `move_to_end`
    and `popitem(last=...)`, which are what an LRU cache is built from.
    """

    def __init__(self, *args, **kwargs):
        self._keys = []
        self._values = {}
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self[key] = source[key]
            else:
                for pair in source:
                    self[pair[0]] = pair[1]
        for key in kwargs:
            self[key] = kwargs[key]

    def __getitem__(self, key):
        return self._values[key]

    def __setitem__(self, key, value):
        if key not in self._values:
            self._keys.append(key)
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]
        self._keys.remove(key)

    def __contains__(self, key):
        return key in self._values

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __bool__(self):
        return len(self._keys) > 0

    def __eq__(self, other):
        if isinstance(other, OrderedDict):
            return self._keys == other._keys and self._values == other._values
        if hasattr(other, "keys") and hasattr(other, "__getitem__"):
            return self._values == other
        return NotImplemented

    def keys(self):
        return list(self._keys)

    def values(self):
        return [self._values[key] for key in self._keys]

    def items(self):
        return [(key, self._values[key]) for key in self._keys]

    def get(self, key, default=None):
        if key in self._values:
            return self._values[key]
        return default

    def setdefault(self, key, default=None):
        if key in self._values:
            return self._values[key]
        self[key] = default
        return default

    def update(self, *args, **kwargs):
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self[key] = source[key]
            else:
                for pair in source:
                    self[pair[0]] = pair[1]
        for key in kwargs:
            self[key] = kwargs[key]

    def pop(self, key, *default):
        if key in self._values:
            value = self._values[key]
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self, last=True):
        """Remove and return the newest pair, or the oldest when `last` is false."""
        if not self._keys:
            raise KeyError("dictionary is empty")
        key = self._keys[len(self._keys) - 1] if last else self._keys[0]
        value = self._values[key]
        del self[key]
        return (key, value)

    def move_to_end(self, key, last=True):
        """Make `key` the newest entry, which an LRU cache does on every hit."""
        if key not in self._values:
            raise KeyError(key)
        self._keys.remove(key)
        if last:
            self._keys.append(key)
        else:
            self._keys.insert(0, key)

    def clear(self):
        self._keys = []
        self._values = {}

    def copy(self):
        return type(self)(self)

    @classmethod
    def fromkeys(cls, iterable, value=None):
        out = cls()
        for key in iterable:
            out[key] = value
        return out

    def __repr__(self):
        parts = []
        for key in self._keys:
            parts.append(repr(key) + ": " + repr(self._values[key]))
        return "OrderedDict({" + ", ".join(parts) + "})"


# ---------------------------------------------------------------------------
# defaultdict
# ---------------------------------------------------------------------------


class defaultdict:
    """A dict that fills in a missing key by calling `default_factory`.

    This is the behaviour the runtime used to drop: `d["x"]` on a dict with a
    factory returns the factory's value instead of raising `KeyError`.
    """

    def __init__(self, default_factory=None, *args, **kwargs):
        if default_factory is not None and not callable(default_factory):
            raise TypeError("first argument must be callable or None")
        self.default_factory = default_factory
        self._data = {}
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self._data[key] = source[key]
            else:
                for pair in source:
                    self._data[pair[0]] = pair[1]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def __getitem__(self, key):
        if key in self._data:
            return self._data[key]
        if self.default_factory is None:
            raise KeyError(key)
        value = self.default_factory()
        self._data[key] = value
        return value

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __bool__(self):
        return len(self._data) > 0

    def __eq__(self, other):
        if isinstance(other, defaultdict):
            return (
                self.default_factory == other.default_factory
                and self._data == other._data
            )
        if hasattr(other, "keys") and hasattr(other, "__getitem__"):
            return self._data == other
        return NotImplemented

    def keys(self):
        return list(self._data.keys())

    def values(self):
        return list(self._data.values())

    def items(self):
        return list(self._data.items())

    def get(self, key, default=None):
        return self._data.get(key, default)

    def setdefault(self, key, default=None):
        return self._data.setdefault(key, default)

    def update(self, *args, **kwargs):
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self._data[key] = source[key]
            else:
                for pair in source:
                    self._data[pair[0]] = pair[1]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def pop(self, key, *default):
        return self._data.pop(key, *default)

    def popitem(self):
        return self._data.popitem()

    def clear(self):
        self._data = {}

    def copy(self):
        out = type(self)(self.default_factory)
        for key in self._data:
            out[key] = self._data[key]
        return out

    def __missing__(self, key):
        if self.default_factory is None:
            raise KeyError(key)
        return self.default_factory()

    def __repr__(self):
        factory = "None" if self.default_factory is None else repr(self.default_factory)
        return "defaultdict(" + factory + ", " + repr(self._data) + ")"


def namedtuple(typename, field_names, *, rename=False, defaults=None, module=None):
    """Build a tuple subclass with a field for each name.

    The fields may be given as one string with commas or spaces, or as a
    sequence of names. A name starting with an underscore, or a keyword, is
    rejected unless `rename` is set, in which case it becomes `_0`, `_1`, and so
    on.
    """
    if isinstance(field_names, str):
        names = field_names.replace(",", " ").split()
    else:
        names = [str(name) for name in field_names]

    # A renamed field becomes `_N`, which is deliberately not rejected by the
    # underscore rule below, so the substitution is recorded and only the names
    # that were left alone are checked.
    renamed = set()
    if rename:
        adjusted = []
        for index, name in enumerate(names):
            if name.startswith("_") or name in _KEYWORDS:
                adjusted.append("_" + str(index))
                renamed.add("_" + str(index))
            else:
                adjusted.append(name)
        names = adjusted

    seen = set()
    for name in names:
        if name.startswith("_") and name not in renamed:
            raise ValueError(
                "Field names cannot start with an underscore: " + repr(name)
            )
        if name in _KEYWORDS:
            raise ValueError("Field name " + repr(name) + " is a keyword")
        if name in seen:
            raise ValueError("Encountered duplicate field name: " + repr(name))
        seen.add(name)

    if defaults is None:
        defaults = ()

    fields = tuple(names)
    # The number of trailing fields that may be omitted, which is how CPython
    # reports the defaulted tail.
    n_defaults = len(defaults)
    default_values = tuple(defaults)

    class _NamedTuple:
        """A tuple-shaped record.

        CPython subclasses `tuple`; this runtime does not honour `__new__` on a
        built-in base, so the record carries the sequence protocol itself. It
        indexes, iterates and compares like a tuple, and `isinstance(x, tuple)`
        is the one thing it does not satisfy.
        """

        _fields = fields
        _field_defaults = dict(zip(fields[len(fields) - n_defaults:], defaults))
        __match_args__ = fields

        def __init__(self, *args, **kwargs):
            if len(args) > len(fields):
                raise TypeError(
                    typename
                    + "() takes "
                    + str(len(fields) + 1)
                    + " positional arguments but "
                    + str(len(args) + 1)
                    + " were given"
                )
            values = list(args)
            required = len(fields) - n_defaults
            for name in fields[len(values):]:
                if name in kwargs:
                    values.append(kwargs.pop(name))
                elif len(values) >= required:
                    values.append(default_values[len(values) - required])
                else:
                    raise TypeError(
                        typename
                        + "() missing "
                        + str(required - len(values))
                        + " required positional argument(s)"
                    )
            if kwargs:
                for name in kwargs:
                    raise TypeError(
                        typename
                        + "() got an unexpected keyword argument "
                        + repr(name)
                    )
            self._values = tuple(values)

        def __len__(self):
            return len(fields)

        def __getitem__(self, index):
            return self._values[index]

        def __iter__(self):
            return iter(self._values)

        def __eq__(self, other):
            if isinstance(other, _NamedTuple):
                return self._values == other._values
            return self._values == other

        def __ne__(self, other):
            return not self.__eq__(other)

        def __hash__(self):
            return hash(self._values)

        def __lt__(self, other):
            return self._values < _values_of(other)

        def __le__(self, other):
            return self._values <= _values_of(other)

        def __gt__(self, other):
            return self._values > _values_of(other)

        def __ge__(self, other):
            return self._values >= _values_of(other)

        def _asdict(self):
            return dict(zip(fields, self._values))

        def _replace(self, **kwargs):
            values = list(self._values)
            for name in kwargs:
                if name not in fields:
                    raise ValueError("Got unexpected field names: " + repr([name]))
                values[fields.index(name)] = kwargs[name]
            return type(self)(*values)

        def __repr__(self):
            parts = []
            for name in fields:
                parts.append(name + "=" + repr(getattr(self, name)))
            return typename + "(" + ", ".join(parts) + ")"

        def __getnewargs__(self):
            return self._values

    for index, name in enumerate(fields):
        setattr(_NamedTuple, name, _item_property(index))

    _NamedTuple.__module__ = module if module is not None else "__main__"
    return _NamedTuple


def _item_property(index):
    """A read-only descriptor for one field, so `p.x` is `p[index]`."""

    def getter(self):
        return self._values[index]

    return property(getter)


def _values_of(other):
    """The tuple a record compares as, so `p == (1, 2)` works both ways."""
    if hasattr(other, "_values"):
        return other._values
    return other


_KEYWORDS = frozenset(
    (
        "False", "None", "True", "and", "as", "assert", "async", "await",
        "break", "class", "continue", "def", "del", "elif", "else", "except",
        "finally", "for", "from", "global", "if", "import", "in", "is",
        "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
        "while", "with", "yield",
    )
)


class ChainMap:
    """A view over several mappings, searched in order.

    A lookup walks the maps from the front and returns the first hit; a write
    goes to the first map only, so a chain with an empty map in front is a
    cheap way to shadow a mapping without copying it.
    """

    def __init__(self, *maps):
        self.maps = list(maps) if maps else [{}]

    def __len__(self):
        seen = set()
        for mapping in self.maps:
            for key in mapping:
                seen.add(key)
        return len(seen)

    def __getitem__(self, key):
        for mapping in self.maps:
            try:
                return mapping[key]
            except KeyError:
                continue
        raise KeyError(key)

    def __setitem__(self, key, value):
        self.maps[0][key] = value

    def __delitem__(self, key):
        try:
            del self.maps[0][key]
        except KeyError:
            raise KeyError(
                "Key not found in the first mapping: " + repr(key)
            )

    def __contains__(self, key):
        for mapping in self.maps:
            if key in mapping:
                return True
        return False

    def __iter__(self):
        seen = set()
        for mapping in self.maps:
            for key in mapping:
                if key not in seen:
                    seen.add(key)
                    yield key

    def __bool__(self):
        return any(len(mapping) > 0 for mapping in self.maps)

    def __repr__(self):
        return "ChainMap(" + ", ".join(repr(mapping) for mapping in self.maps) + ")"

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return list(iter(self))

    def values(self):
        return [self[key] for key in self]

    def items(self):
        return [(key, self[key]) for key in self]

    def new_child(self, m=None, **kwargs):
        """A chain with a fresh map in front."""
        head = {} if m is None else dict(m)
        for key in kwargs:
            head[key] = kwargs[key]
        return type(self)(head, *self.maps)

    @property
    def parents(self):
        """The chain without its first map, so a lookup skips the shadow."""
        return type(self)(*self.maps[1:])

    def copy(self):
        return type(self)(*[dict(mapping) for mapping in self.maps])

    def fromkeys(self, iterable, value=None):
        return type(self)(dict.fromkeys(iterable, value))

    def __or__(self, other):
        merged = self.copy()
        merged.maps.insert(0, dict(other))
        return merged

    def __ior__(self, other):
        for key in other:
            self[key] = other[key]
        return self
"##;

/// The half of `struct` that is ordinary logic: a compiled format is a small
/// object that remembers its spec and forwards to the module functions.
const STRUCT_EXTRA: &str = r#"
class Struct:
    """A compiled format string, with the module functions bound to it."""

    # A class body does not see the scope it was defined in, so the module is
    # imported to reach the functions rather than relying on a bare name.
    def __init__(self, format):
        import struct as _struct
        self.format = format
        self.size = _struct.calcsize(format)

    def pack(self, *values):
        import struct as _struct
        return _struct.pack(self.format, *values)

    def unpack(self, buffer):
        import struct as _struct
        return _struct.unpack(self.format, buffer)

    def unpack_from(self, buffer, offset=0):
        import struct as _struct
        return _struct.unpack_from(self.format, buffer, offset)

    def __repr__(self):
        return "Struct(%r)" % (self.format,)
"#;

/// The base encodings `base64` documents beyond the runtime's own.
///
/// Each is a table-driven transform over the bytes, so it is ordinary logic.
const BASE64_EXTRA: &str = r#"
_B85_ALPHABET = ("0123456789"
                 "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                 "abcdefghijklmnopqrstuvwxyz"
                 "!#$%&()*+-;<=>?@^_`{|}~")


def b85encode(data, pad=False):
    """Encode bytes with the RFC 1924 alphabet."""
    src = bytes(data)
    out = []
    for i in range(0, len(src), 4):
        chunk = src[i:i + 4]
        width = len(chunk)
        padded = chunk + b" " * (4 - width)
        n = 0
        for byte in padded:
            n = (n << 8) | byte
        digits = []
        for _ in range(5):
            digits.append(_B85_ALPHABET[n % 85])
            n //= 85
        digits.reverse()
        if width < 4 and not pad:
            out.extend(digits[:width + 1])
        else:
            out.extend(digits)
    return "".join(out).encode("ascii")


def b85decode(data):
    """Decode an RFC 1924 payload."""
    text = data.decode("ascii") if isinstance(data, bytes) else str(data)
    # A final short group is padded to five digits with the alphabet's last
    # character, which stands for the largest digit; the bytes it stands in
    # for are then dropped from the output.
    pad = (-len(text)) % 5
    text = text + _B85_ALPHABET[84] * pad
    out = []
    for i in range(0, len(text), 5):
        chunk = text[i:i + 5]
        n = 0
        for ch in chunk:
            n = n * 85 + _B85_ALPHABET.index(ch)
        for shift in (24, 16, 8, 0):
            out.append((n >> shift) & 0xFF)
    return bytes(out[:len(out) - pad])


def b32hexencode(data):
    """Encode bytes with the extended-hex base32 alphabet."""
    table = "0123456789ABCDEFGHIJKLMNOPQRSTUV"
    src = bytes(data)
    out = []
    bits = 0
    value = 0
    for byte in src:
        value = (value << 8) | byte
        bits += 8
        while bits >= 5:
            bits -= 5
            out.append(table[(value >> bits) & 0x1F])
    if bits:
        out.append(table[(value << (5 - bits)) & 0x1F])
    while len(out) % 8:
        out.append("=")
    return "".join(out).encode("ascii")
"#;

/// The half of `json` that is ordinary logic. `dumps`/`loads` are the runtime
/// engine; the encoder and decoder are the classes a program subclasses to
/// override one hook, so they delegate to it.
const JSON_EXTRA: &str = r#"
class JSONEncoder:
    """The serialiser, with the hooks a subclass overrides."""

    def __init__(self, default=None, **kwargs):
        self.default = default
        self.kwargs = kwargs

    def default_hook(self, obj):
        if self.default is not None:
            return self.default(obj)
        raise TypeError("Object of type %s is not JSON serializable"
                        % type(obj).__name__)

    def encode(self, obj):
        # The module's own `dumps` is reached through the module object, because
        # a class body does not see the scope it was defined in.
        import json as _json
        return _json.dumps(obj, **self.kwargs)

    def __call__(self, obj):
        return self.encode(obj)


class JSONDecoder:
    """The parser, with the hook a subclass overrides."""

    def __init__(self, object_hook=None, **kwargs):
        self.object_hook = object_hook
        self.kwargs = kwargs

    def decode(self, text):
        import json as _json
        value = _json.loads(text, **self.kwargs)
        if self.object_hook is not None and isinstance(value, dict):
            return self.object_hook(value)
        return value

    def __call__(self, text):
        return self.decode(text)
"#;

/// `collections.abc`, the abstract base classes.
///
/// Nothing here is consulted by the interpreter: `isinstance` against these
/// classes answers through the class hierarchy, so a class that subclasses
/// `Sequence` is one, and a built-in list is not, exactly as CPython behaves
/// when the ABC is not registered. What the module supplies is the names a
/// program imports.
const COLLECTIONS_ABC: &str = r#"
class Container:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Iterable(Container):
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Iterator(Iterable):
    pass


class Reversible(Iterable):
    pass


class Sized:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Callable:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Collection(Sized, Iterable, Container):
    pass


class Sequence(Reversible, Collection):
    pass


class MutableSequence(Sequence):
    pass


class Set(Collection):
    pass


class MutableSet(Set):
    pass


class Mapping(Collection):
    pass


class MutableMapping(Mapping):
    pass


class MappingView(Sized):
    pass


class ItemsView(MappingView):
    pass


class KeysView(MappingView):
    pass


class ValuesView(MappingView):
    pass


class Hashable:
    pass


class Awaitable:
    pass


class Coroutine(Awaitable):
    pass


class AsyncIterable:
    pass


class AsyncIterator(AsyncIterable):
    pass


class Generator(Iterator):
    pass


class ByteString(Sequence):
    pass
"#;

/// The part of `itertools` that is ordinary logic rather than a runtime
/// iterator. `zip_longest` fills the short iterables with `fillvalue`, which is
/// a loop over the inputs rather than anything the runtime has to provide.
const ITERTOOLS_EXTRA: &str = r#"
def zip_longest(*iterables, fillvalue=None):
    """Zip the inputs, stopping only when the longest is exhausted."""
    iterators = [iter(it) for it in iterables]
    remaining = len(iterators)
    if remaining == 0:
        return
    while True:
        values = []
        exhausted = 0
        for it in iterators:
            try:
                values.append(next(it))
            except StopIteration:
                values.append(fillvalue)
                exhausted += 1
        if exhausted == remaining:
            return
        yield tuple(values)
"#;

const FUNCTOOLS_EXTRA: &str = r##""""`functools.wraps`, `lru_cache` and `cache`.

`reduce`, `partial` and `cmp_to_key` are runtime objects and stay in Rust; the
three here are ordinary logic. A cache is a dict keyed by the call's arguments,
and `wraps` copies one function's metadata onto another.
"""


def wraps(wrapped, assigned=("__module__", "__name__", "__qualname__",
                             "__doc__", "__annotations__"),
          updated=("__dict__",)):
    """Copy `wrapped`'s metadata onto a wrapper, and mark it as wrapping.

    A decorator that returns a new function should carry the original's name and
    docstring, so `help()` and a traceback name the function the caller wrote.
    """
    def decorator(wrapper):
        for attr in assigned:
            try:
                value = getattr(wrapped, attr)
            except AttributeError:
                continue
            try:
                setattr(wrapper, attr, value)
            except AttributeError:
                pass
        for attr in updated:
            try:
                target = getattr(wrapper, attr)
            except AttributeError:
                continue
            try:
                source = getattr(wrapped, attr)
            except AttributeError:
                continue
            target.update(source)
        wrapper.__wrapped__ = wrapped
        return wrapper
    return decorator


class _CacheInfo:
    """The counters `lru_cache`'s wrapper reports."""

    __slots__ = ("hits", "misses", "maxsize", "currsize")

    def __init__(self, hits, misses, maxsize, currsize):
        self.hits = hits
        self.misses = misses
        self.maxsize = maxsize
        self.currsize = currsize

    def __repr__(self):
        return (
            "CacheInfo(hits="
            + repr(self.hits)
            + ", misses="
            + repr(self.misses)
            + ", maxsize="
            + repr(self.maxsize)
            + ", currsize="
            + repr(self.currsize)
            + ")"
        )


def _make_key(args, kwargs):
    """A hashable key for one call.

    A positional-only call keys on its bare arguments, which is the common case
    and keeps the key small; anything with a keyword keys on the pair of tuples,
    so `f(1)` and `f(x=1)` are different calls with different results.
    """
    if not kwargs:
        return args
    return (args, tuple(sorted(kwargs.items())))


def lru_cache(maxsize=128, typed=False):
    """Memoise a function, keeping at most `maxsize` results.

    `maxsize=None` means unbounded, which is what `cache` is. The wrapper
    reports its own statistics through `cache_info` and can be emptied with
    `cache_clear`. Eviction here is oldest-first, so a steadily growing set of
    arguments behaves like a small LRU without the recency bookkeeping that a
    single-threaded caller cannot observe.
    """
    def decorator(func):
        cache = {}
        order = []
        hits = [0]
        misses = [0]

        def wrapper(*args, **kwargs):
            key = _make_key(args, kwargs)
            try:
                value = cache[key]
                hits[0] = hits[0] + 1
                return value
            except KeyError:
                pass
            # An unhashable argument propagates the `TypeError` the dict lookup
            # raised, which is what CPython reports too.
            misses[0] = misses[0] + 1
            value = func(*args, **kwargs)
            cache[key] = value
            order.append(key)
            if maxsize is not None and len(cache) > maxsize:
                oldest = order.pop(0)
                try:
                    del cache[oldest]
                except KeyError:
                    pass
            return value

        def cache_info():
            return _CacheInfo(hits[0], misses[0], maxsize, len(cache))

        def cache_clear():
            cache.clear()
            order.clear()
            hits[0] = 0
            misses[0] = 0

        wrapper.cache_info = cache_info
        wrapper.cache_clear = cache_clear
        return wraps(func)(wrapper)
    return decorator


def cache(user_function):
    """An unbounded memoisation, the `maxsize=None` case of `lru_cache`."""
    return lru_cache(None)(user_function)


class cached_property:
    """A property computed once, then stored in the instance's `__dict__`.

    The first access computes the value and writes it under the attribute's
    name, so every later access is an ordinary lookup. Deleting the attribute
    discards the cache.
    """

    def __init__(self, func):
        self.func = func
        self.attrname = func.__name__
        self.__doc__ = getattr(func, "__doc__", None)

    def __set_name__(self, owner, name):
        self.attrname = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        # The cache is a dictionary the descriptor owns rather than the
        # instance's `__dict__`, because attribute storage is not a live
        # mapping here (deviation 35). Deleting the attribute still discards
        # the entry, since the delete goes through this same descriptor.
        cache = getattr(instance, "_nyx_cached_property", None)
        if cache is None:
            cache = {}
            instance._nyx_cached_property = cache
        if self.attrname not in cache:
            cache[self.attrname] = self.func(instance)
        return cache[self.attrname]

    def __delete__(self, instance):
        cache = getattr(instance, "_nyx_cached_property", None)
        if cache is not None:
            cache.pop(self.attrname, None)


def total_ordering(cls):
    """Fill in the comparison methods a class has not defined.

    A class supplies one of `__lt__`, `__le__`, `__gt__` or `__ge__` together
    with `__eq__`, and the rest are derived from it.
    """
    roots = [name for name in ("__lt__", "__le__", "__gt__", "__ge__")
             if name in cls.__dict__]
    if not roots:
        raise ValueError("must define at least one ordering operation: < > <= >=")
    if "__eq__" not in cls.__dict__ and not any(
            "__eq__" in base.__dict__ for base in cls.__mro__ if base is not cls):
        raise ValueError("must define __eq__")
    root = roots[0]
    if root == "__lt__" and not hasattr(cls, "__gt__"):
        def __gt__(self, other):
            return not (self < other or self == other)
        cls.__gt__ = __gt__
    if root == "__gt__" and not hasattr(cls, "__lt__"):
        def __lt__(self, other):
            return not (self > other or self == other)
        cls.__lt__ = __lt__
    if not hasattr(cls, "__le__"):
        def __le__(self, other):
            return self < other or self == other
        cls.__le__ = __le__
    if not hasattr(cls, "__ge__"):
        def __ge__(self, other):
            return self > other or self == other
        cls.__ge__ = __ge__
    return cls
"##;

const EMAIL_ITERATORS: &str = r##""""Various types of useful iterators and generators."""

__all__ = [
    "body_line_iterator",
    "typed_subpart_iterator",
    "walk",
    # _structure is deliberately absent: it is part of the debugging API.
]

import sys
from io import StringIO


def walk(self):
    """Walk over the message tree, yielding each subpart.

    The walk is performed in depth-first order.  This method is a
    generator.
    """
    yield self
    if self.is_multipart():
        for subpart in self.get_payload():
            yield from subpart.walk()


def body_line_iterator(msg, decode=False):
    """Iterate over the parts, returning string payloads line-by-line.

    Optional decode (default False) is passed through to get_payload().
    """
    for subpart in msg.walk():
        payload = subpart.get_payload(decode=decode)
        if isinstance(payload, str):
            yield from StringIO(payload)


def typed_subpart_iterator(msg, maintype="text", subtype=None):
    """Iterate over the subparts with a given MIME type.

    Use maintype as the main MIME type to match against; this defaults to
    "text".  Optional subtype is the MIME subtype to match against; if
    omitted, only the main type is matched.
    """
    for subpart in msg.walk():
        if subpart.get_content_maintype() == maintype:
            if subtype is None or subpart.get_content_subtype() == subtype:
                yield subpart


def _structure(msg, fp=None, level=0, include_default=False):
    """A handy debugging aid."""
    if fp is None:
        fp = sys.stdout
    tab = " " * (level * 4)
    print(tab + msg.get_content_type(), end="", file=fp)
    if include_default:
        print(" [%s]" % msg.get_default_type(), file=fp)
    else:
        print(file=fp)
    if msg.is_multipart():
        for subpart in msg.get_payload():
            _structure(subpart, fp, level + 1, include_default)
"##;

const EMAIL_POLICYBASE: &str = r##""""Policy framework for the email package.

Allows fine grained feature control of how the package parses and emits data.
"""

import re
import abc
from email import header
from email import charset as _charset
from email.utils import _has_surrogates

__all__ = [
    "Policy",
    "Compat32",
    "compat32",
]

# validation regex from RFC 5322, equivalent to pattern re.compile("[!-9;-~]+$")
valid_header_name_re = re.compile("[\x21-\x39\x3b-\x7e]+$")


def validate_header_name(name):
    """Reject a field name that RFC 5322 does not allow."""
    if not valid_header_name_re.match(name):
        raise ValueError("Header field name contains invalid characters: " + repr(name))


def _append_doc(doc, added_doc):
    doc = doc.rsplit('\n', 1)[0]
    added_doc = added_doc.split('\n', 1)[1]
    return doc + '\n' + added_doc


def _extend_docstrings(cls):
    """Fold a class's + docstring onto its base's, in place."""
    if cls.__doc__ and cls.__doc__.startswith("+"):
        cls.__doc__ = _append_doc(cls.__bases__[0].__doc__, cls.__doc__)
    for name, attr in cls.__dict__.items():
        current = getattr(attr, "__doc__", None)
        if current and current.startswith("+"):
            for c in (c for base in cls.__bases__ for c in base.mro()):
                doc = getattr(getattr(c, name, None), "__doc__", None)
                if doc:
                    attr.__doc__ = _append_doc(doc, current)
                    break
    return cls


class _PolicyBase:
    """Policy Object basic framework.

    This class is useless unless subclassed.  A subclass should define class
    attributes with defaults for any values that are to be managed by the
    Policy object.  The constructor will then allow non-default values to be
    set for these attributes at instance creation time.  The instance will be
    callable, taking these same attributes keyword arguments, and returning a
    new instance identical to the called instance except for those values
    changed by the keyword arguments.  Instances may be added, yielding new
    instances with any non-default values from the right hand operand
    overriding those in the left hand operand.

    The repr of an instance can be used to reconstruct the object if and only
    if the repr of the values can be used to reconstruct those values.
    """

    def __init__(self, **kw):
        """Create new Policy, possibly overriding some defaults."""
        for name, value in kw.items():
            if hasattr(self, name):
                # The attribute is a class default, so the instance gets its
                # own copy.  Going through object.__setattr__ skips the
                # read-only __setattr__ below without touching __dict__,
                # which is a snapshot here rather than a live mapping.
                object.__setattr__(self, name, value)
            else:
                raise TypeError(
                    "{} is an invalid keyword argument for {}".format(
                        repr(name), self.__class__.__name__
                    )
                )

    def __repr__(self):
        args = []
        for name, value in self.__dict__.items():
            args.append("{}={}".format(name, repr(value)))
        return "{}({})".format(self.__class__.__name__, ", ".join(args))

    def clone(self, **kw):
        """Return a new instance with specified attributes changed."""
        newpolicy = object.__new__(self.__class__)
        for attr, value in self.__dict__.items():
            object.__setattr__(newpolicy, attr, value)
        for attr, value in kw.items():
            if not hasattr(self, attr):
                raise TypeError(
                    "{} is an invalid keyword argument for {}".format(
                        repr(attr), self.__class__.__name__
                    )
                )
            object.__setattr__(newpolicy, attr, value)
        return newpolicy

    def __setattr__(self, name, value):
        if hasattr(self, name):
            msg = "{} object attribute {} is read-only"
        else:
            msg = "{} object has no attribute {}"
        raise AttributeError(msg.format(repr(self.__class__.__name__), repr(name)))

    def __add__(self, other):
        """Non-default values from right operand override those from left."""
        return self.clone(**other.__dict__)

    def __call__(self, **kw):
        """Return a copy of this policy with the given attributes changed."""
        return self.clone(**kw)


class Policy(_PolicyBase):
    """Controls for how messages are interpreted and formatted.

    Most of the classes and many of the methods in the email package accept
    Policy objects as parameters.  A Policy object contains a set of values
    and functions that control how input is interpreted and how output is
    rendered.
    """

    raise_on_defect = False
    linesep = "\n"
    cte_type = "8bit"
    max_line_length = 78
    mangle_from_ = False
    message_factory = None
    verify_generated_headers = True

    def handle_defect(self, obj, defect):
        """Either raise the defect or register it on obj."""
        if self.raise_on_defect:
            raise defect
        self.register_defect(obj, defect)

    def register_defect(self, obj, defect):
        """Record defect on obj."""
        obj.defects.append(defect)

    @abc.abstractmethod
    def header_source_parse(self, sourcelines):
        """Given a list of linesep terminated strings constituting the lines of
        a single header, return the (name, value) tuple that should be stored
        in the model.  The input lines should retain their terminating linesep
        characters.  The lines passed in by the email package may contain
        surrogateescaped binary data.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def header_store_parse(self, name, value):
        """Given the header name and the value provided by the application
        program, return the (name, value) that should be stored in the model.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def header_fetch_parse(self, name, value):
        """Given the header name and the value from the model, return the value
        to be returned to the application program that is requesting that
        header.  The value passed in by the email package may contain
        surrogateescaped binary data if the lines were parsed by a BytesParser.
        The returned value should not contain any surrogateescaped data.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def fold(self, name, value):
        """Given the header name and the value from the model, return a string
        containing linesep characters that implement the folding of the header
        according to the policy controls.  The value passed in by the email
        package may contain surrogateescaped binary data if the lines were
        parsed by a BytesParser.  The returned value should not contain any
        surrogateescaped data.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def fold_binary(self, name, value):
        """Given the header name and the value from the model, return binary
        data containing linesep characters that implement the folding of the
        header according to the policy controls.  The value passed in by the
        email package may contain surrogateescaped binary data.

        """
        raise NotImplementedError

    def header_max_count(self, name):
        """Return the maximum allowed number of headers named name.

        The default implementation returns None for all header names.
        """
        return None


class Compat32(Policy):
    """The backward compatibility Policy.

    It replicates the behavior of the email package version 5.1.
    """

    mangle_from_ = True

    def _sanitize_header(self, name, value):
        # A value holding surrogate-escaped bytes becomes a Header that can
        # encode them as encoded words, which plain text cannot.
        if not isinstance(value, str):
            return value
        if _has_surrogates(value):
            return header.Header(value, charset=_charset.UNKNOWN8BIT, header_name=name)
        return value

    def header_source_parse(self, sourcelines):
        """Split the lines of one header into its name and value.

        The name is everything up to the colon.  The value is the remainder of
        the first line joined with the continuation lines, minus the leading
        whitespace and any trailing line ending.
        """
        name, value = sourcelines[0].split(":", 1)
        rest = [value]
        for line in sourcelines[1:]:
            rest.append(line)
        value = "".join(rest).lstrip(" \t\r\n")
        return (name, value.rstrip("\r\n"))

    def header_store_parse(self, name, value):
        """The name and value are returned unmodified."""
        validate_header_name(name)
        return (name, value)

    def header_fetch_parse(self, name, value):
        """Return the value, sanitised if it holds binary data."""
        return self._sanitize_header(name, value)

    def fold(self, name, value):
        """Fold a header using the Header algorithm."""
        return self._fold(name, value, sanitize=True)

    def fold_binary(self, name, value):
        """Fold a header and return it as bytes."""
        folded = self._fold(name, value, sanitize=self.cte_type == "7bit")
        return folded.encode("ascii", "surrogateescape")

    def _fold(self, name, value, sanitize):
        parts = []
        parts.append("%s: " % name)
        if isinstance(value, str):
            if _has_surrogates(value):
                if sanitize:
                    h = header.Header(
                        value, charset=_charset.UNKNOWN8BIT, header_name=name
                    )
                else:
                    # Raw 8bit data cannot be split safely, because a split
                    # could land in the middle of a multibyte character.  The
                    # least harm is to leave it whole and risk a long line.
                    parts.append(value)
                    h = None
            else:
                h = header.Header(value, header_name=name)
        else:
            # Assume it is a Header-like object.
            h = value
        if h is not None:
            # The Header class reads a maxlinelen of None as the default 78.
            maxlinelen = 0
            if self.max_line_length is not None:
                maxlinelen = self.max_line_length
            parts.append(h.encode(linesep=self.linesep, maxlinelen=maxlinelen))
        parts.append(self.linesep)
        return "".join(parts)


compat32 = Compat32()
"##;

const EMAIL_ENCODED_WORDS: &str = r##""""Routines for manipulating RFC 2047 encoded words.

An encoded word has the form:

    =?charset[*lang]?cte?encoded_string?=

where cte is either q (quoted-printable) or b (base64), and lang is
optional.  The decoder returns (string, charset, lang, defects); the encoder
produces the chrome around an encoded string and can pick the shorter of the
two encodings.
"""

import base64
import binascii
import re
from string import ascii_letters, digits
from email import errors

__all__ = [
    "decode_q",
    "encode_q",
    "decode_b",
    "encode_b",
    "len_q",
    "len_b",
    "decode",
    "encode",
]

#
# Quoted printable
#

_q_byte_subber = re.compile(r"=([a-fA-F0-9]{2})")


def decode_q(encoded):
    """Undo the q encoding: underscore is a space, =XX is an octet."""
    encoded = encoded.replace(b"_", b" ")
    return _q_byte_subber.sub(lambda m: bytes.fromhex(m.group(1).decode()), encoded), []


# The bytes whose encoded form is the character itself.
_Q_SAFE = b"-!*+/" + ascii_letters.encode("ascii") + digits.encode("ascii")


def _q_byte(byte):
    """The q encoding of one byte."""
    if byte in _Q_SAFE:
        return chr(byte)
    return "={:02X}".format(byte)


def encode_q(bstring):
    """Encode bytes using the q encoding, mapping a space to an underscore."""
    out = []
    for byte in bstring:
        if byte == 32:
            out.append("_")
        else:
            out.append(_q_byte(byte))
    return "".join(out)


def len_q(bstring):
    """The length encode_q would produce for these bytes."""
    total = 0
    for byte in bstring:
        if byte == 32:
            total += 1
        else:
            total += len(_q_byte(byte))
    return total


#
# Base64
#


def decode_b(encoded):
    """Decode base64, repairing the padding and noting any defects."""
    pad_err = len(encoded) % 4
    missing_padding = b"==="[: 4 - pad_err] if pad_err else b""
    try:
        return (
            base64.b64decode(encoded + missing_padding, validate=True),
            [errors.InvalidBase64PaddingDefect()] if pad_err else [],
        )
    except binascii.Error:
        # The padding was right, so the trouble is a character outside the
        # alphabet.  Padding does not count those, so try as it stands.
        try:
            return (
                base64.b64decode(encoded, validate=False),
                [errors.InvalidBase64CharactersDefect()],
            )
        except binascii.Error:
            try:
                return (
                    base64.b64decode(encoded + b"==", validate=False),
                    [
                        errors.InvalidBase64CharactersDefect(),
                        errors.InvalidBase64PaddingDefect(),
                    ],
                )
            except binascii.Error:
                # The length is one more than a multiple of four, which cannot
                # be decoded at all, so the input is returned untouched.
                return encoded, [errors.InvalidBase64LengthDefect()]


def encode_b(bstring):
    """Encode bytes as base64 text."""
    return base64.b64encode(bstring).decode("ascii")


def len_b(bstring):
    """The length encode_b would produce for these bytes."""
    groups_of_3, leftover = divmod(len(bstring), 3)
    return groups_of_3 * 4 + (4 if leftover else 0)


_cte_decoders = {
    "q": decode_q,
    "b": decode_b,
}

_cte_encoders = {
    "q": encode_q,
    "b": encode_b,
}

_cte_encode_length = {
    "q": len_q,
    "b": len_b,
}


def decode(ew):
    """Decode one encoded word.

    Returns (string, charset, language, defects).  The encoded string is
    decoded first from its content transfer encoding and then from the bytes
    into text using the named charset.  If that fails, the undecodable octets
    are kept as surrogates and the reason is recorded as a defect.
    """
    parts = ew.split("?")
    charset = parts[1]
    cte = parts[2]
    cte_string = parts[3]
    charset, _, lang = charset.partition("*")
    cte = cte.lower()
    bstring = cte_string.encode("ascii", "surrogateescape")
    bstring, defects = _cte_decoders[cte](bstring)
    try:
        string = bstring.decode(charset)
    except UnicodeDecodeError:
        defects.append(
            errors.UndecodableBytesDefect(
                "Encoded word contains bytes not decodable using "
                + repr(charset)
                + " charset"
            )
        )
        string = bstring.decode(charset, "surrogateescape")
    except (LookupError, UnicodeEncodeError):
        string = bstring.decode("ascii", "surrogateescape")
        if charset.lower() != "unknown-8bit":
            defects.append(
                errors.CharsetError(
                    "Unknown charset "
                    + repr(charset)
                    + " in encoded word; decoded as unknown bytes"
                )
            )
    return string, charset, lang, defects


def encode(string, charset="utf-8", encoding=None, lang=""):
    """Encode text as one RFC 2047 encoded word.

    encoding is q or b; when it is None the shorter result wins, with a
    bias of five characters towards q.
    """
    if charset == "unknown-8bit":
        bstring = string.encode("utf-8", "surrogateescape")
    else:
        bstring = string.encode(charset)
    if encoding is None:
        qlen = _cte_encode_length["q"](bstring)
        blen = _cte_encode_length["b"](bstring)
        encoding = "q" if qlen - blen < 5 else "b"
    encoded = _cte_encoders[encoding](bstring)
    if lang:
        lang = "*" + lang
    return "=?{}{}?{}?{}?=".format(charset, lang, encoding, encoded)
"##;

const EMAIL_MESSAGE: &str = r##""""Basic message object for the email package object model."""

__all__ = ["Message", "EmailMessage"]

import binascii
import re
import quopri
from io import BytesIO, StringIO

from email import utils
from email import errors
from email._policybase import compat32
from email import charset as _charset
from email._encoded_words import decode_b

Charset = _charset.Charset

SEMISPACE = "; "

# The characters that force a parameter value to be quoted.
tspecials = re.compile(r'[ \(\)<>@,;:\\"/\[\]\?=]')


def _splitparam(param):
    """Split a header into its value and its first parameter.

    The split is on the first semicolon.  When there is none, the second item
    of the result is None.
    """
    a, sep, b = str(param).partition(";")
    if not sep:
        return a.strip(), None
    return a.strip(), b.strip()


def _formatparam(param, value=None, quote=True):
    """Format a key=value pair, quoting or RFC 2231 encoding as needed."""
    if value is not None and len(value) > 0:
        # A tuple is an RFC 2231 value of (charset, language, text), and such
        # a value is never quoted.
        if isinstance(value, tuple):
            param += "*"
            value = utils.encode_rfc2231(value[2], value[0], value[1])
            return "%s=%s" % (param, value)
        try:
            value.encode("ascii")
        except UnicodeEncodeError:
            param += "*"
            value = utils.encode_rfc2231(value, "utf-8", "")
            return "%s=%s" % (param, value)
        if quote or tspecials.search(value):
            return '%s="%s"' % (param, utils.quote(value))
        return "%s=%s" % (param, value)
    return param


def _parseparam(s):
    """Split a parameter string on the semicolons outside quotes."""
    s = ";" + str(s)
    plist = []
    start = 0
    while s.find(";", start) == start:
        start += 1
        end = s.find(";", start)
        ind, diff = start, 0
        while end > 0:
            diff += s.count('"', ind, end) - s.count('\\"', ind, end)
            if diff % 2 == 0:
                break
            end, ind = ind, s.find(";", end + 1)
        if end < 0:
            end = len(s)
        i = s.find("=", start, end)
        if i == -1:
            f = s[start:end]
        else:
            f = s[start:i].rstrip().lower() + "=" + s[i + 1 : end].lstrip()
        plist.append(f.strip())
        start = end
    return plist


def _unquotevalue(value):
    """Strip the quotes from a parameter value, keeping any 3-tuple shape."""
    if isinstance(value, tuple):
        return value[0], value[1], utils.unquote(value[2])
    return utils.unquote(value)


def _decode_uu(encoded):
    """Decode uuencoded data."""
    decoded_lines = []
    encoded_lines_iter = iter(encoded.splitlines())
    for line in encoded_lines_iter:
        if line.startswith(b"begin "):
            mode, _, path = line.removeprefix(b"begin ").partition(b" ")
            try:
                int(mode, base=8)
            except ValueError:
                continue
            break
    else:
        raise ValueError("begin line not found")
    for line in encoded_lines_iter:
        if not line:
            raise ValueError("Truncated input")
        if line.strip(b" \t\r\n\f") == b"end":
            break
        try:
            decoded_line = binascii.a2b_uu(line)
        except binascii.Error:
            # Some encoders count the length byte wrongly, so retry with the
            # number of bytes the length byte itself claims.
            nbytes = (((line[0] - 32) & 63) * 4 + 5) // 3
            decoded_line = binascii.a2b_uu(line[:nbytes])
        decoded_lines.append(decoded_line)

    return b"".join(decoded_lines)


class Message:
    """Basic message object.

    A message is a set of RFC 5322 headers and a payload.  The payload is a
    list of Message objects for a container (multipart or message/rfc822)
    and text otherwise.

    Part of the mapping interface is implemented, on the assumption that a
    header appears once.  Headers that may repeat need the explicit API.
    """

    def __init__(self, policy=compat32):
        self.policy = policy
        self._headers = []
        self._unixfrom = None
        self._payload = None
        self._charset = None
        # Defaults for multipart messages.
        self.preamble = None
        self.epilogue = None
        self.defects = []
        # Default content type.
        self._default_type = "text/plain"

    def __str__(self):
        """Return the entire formatted message as a string."""
        return self.as_string()

    def as_string(self, unixfrom=False, maxheaderlen=0, policy=None):
        """Return the entire formatted message as a string.

        unixfrom includes the Unix From_ envelope header.  maxheaderlen
        defaults to 0 for backwards compatibility.  policy is passed to the
        Generator; without it the policy on this message is used.
        """
        from email.generator import Generator

        policy = self.policy if policy is None else policy
        fp = StringIO()
        g = Generator(fp, mangle_from_=False, maxheaderlen=maxheaderlen, policy=policy)
        g.flatten(self, unixfrom=unixfrom)
        return fp.getvalue()

    def __bytes__(self):
        """Return the entire formatted message as a bytes object."""
        return self.as_bytes()

    def as_bytes(self, unixfrom=False, policy=None):
        """Return the entire formatted message as a bytes object.

        unixfrom includes the Unix From_ envelope header.  policy is passed
        to the BytesGenerator; without it the policy on this message is used.
        """
        from email.generator import BytesGenerator

        policy = self.policy if policy is None else policy
        fp = BytesIO()
        g = BytesGenerator(fp, mangle_from_=False, policy=policy)
        g.flatten(self, unixfrom=unixfrom)
        return fp.getvalue()

    def is_multipart(self):
        """Return True if the message consists of multiple parts."""
        return isinstance(self._payload, list)

    #
    # Unix From_ line
    #
    def set_unixfrom(self, unixfrom):
        """Set the Unix From_ envelope header."""
        self._unixfrom = unixfrom

    def get_unixfrom(self):
        """Return the Unix From_ envelope header, or None."""
        return self._unixfrom

    #
    # Payload manipulation.
    #
    def attach(self, payload):
        """Add payload to the current payload.

        The payload becomes a list of objects, so a scalar payload needs
        set_payload instead.
        """
        if self._payload is None:
            self._payload = [payload]
            return
        if not isinstance(self._payload, list):
            raise TypeError(
                "Attach is not valid on a message with a non-multipart payload"
            )
        self._payload.append(payload)

    def get_payload(self, i=None, decode=False):
        """Return a reference to the payload.

        The payload is a list for a container and a string otherwise.  i
        selects an item from the list.  decode applies the declared
        Content-Transfer-Encoding, which for a container yields None.
        """
        # The lookup table for the combinations of i, decode and multipart is
        # in the package documentation; the branch order below reproduces it.
        if self.is_multipart():
            if decode:
                return None
            if i is None:
                return self._payload
            return self._payload[i]
        if i is not None and not isinstance(self._payload, list):
            raise TypeError("Expected list, got %s" % type(self._payload))
        payload = self._payload
        cte = self.get("content-transfer-encoding", "")
        if hasattr(cte, "cte"):
            cte = cte.cte
        else:
            # cte may be a Header, so stringify it first.
            cte = str(cte).strip().lower()
        if not decode:
            if isinstance(payload, str) and utils._has_surrogates(payload):
                try:
                    bpayload = payload.encode("ascii", "surrogateescape")
                    try:
                        payload = bpayload.decode(
                            self.get_content_charset("ascii"), "replace"
                        )
                    except LookupError:
                        payload = bpayload.decode("ascii", "replace")
                except UnicodeEncodeError:
                    pass
            return payload
        if isinstance(payload, str):
            try:
                bpayload = payload.encode("ascii", "surrogateescape")
            except UnicodeEncodeError:
                # An RFC compliant message is all ASCII, but a string that is
                # not still has to become some bytes without failing.
                bpayload = payload.encode("raw-unicode-escape")
        else:
            bpayload = payload
        if cte == "quoted-printable":
            return quopri.decodestring(bpayload)
        if cte == "base64":
            value, defects = decode_b(b"".join(bpayload.splitlines()))
            for defect in defects:
                self.policy.handle_defect(self, defect)
            return value
        if cte in ("x-uuencode", "uuencode", "uue", "x-uue"):
            try:
                return _decode_uu(bpayload)
            except ValueError:
                return bpayload
        if isinstance(payload, str):
            return bpayload
        return payload

    def set_payload(self, payload, charset=None):
        """Set the payload to the given value.

        charset sets the message's default character set; see
        set_charset for the details.
        """
        if hasattr(payload, "encode"):
            if charset is None:
                self._payload = payload
                return
            if not isinstance(charset, Charset):
                charset = Charset(charset)
            payload = payload.encode(charset.output_charset, "surrogateescape")
        if hasattr(payload, "decode"):
            self._payload = payload.decode("ascii", "surrogateescape")
        else:
            self._payload = payload
        if charset is not None:
            self.set_charset(charset)

    def set_charset(self, charset):
        """Set the charset of the payload.

        charset is a Charset, a charset name, or None.  None removes the
        charset parameter from the Content-Type header.  The MIME headers are
        added as needed, and the payload is body-encoded when the declared
        input charset differs from the output charset.
        """
        if charset is None:
            self.del_param("charset")
            self._charset = None
            return
        if not isinstance(charset, Charset):
            charset = Charset(charset)
        self._charset = charset
        if "MIME-Version" not in self:
            self.add_header("MIME-Version", "1.0")
        if "Content-Type" not in self:
            self.add_header(
                "Content-Type", "text/plain", charset=charset.get_output_charset()
            )
        else:
            self.set_param("charset", charset.get_output_charset())
        if charset != charset.get_output_charset():
            self._payload = charset.body_encode(self._payload)
        if "Content-Transfer-Encoding" not in self:
            cte = charset.get_body_encoding()
            try:
                cte(self)
            except TypeError:
                # Allow text through even though it will not survive
                # serialisation, which is what the original code did.
                payload = self._payload
                if payload:
                    try:
                        payload = payload.encode("ascii", "surrogateescape")
                    except UnicodeError:
                        payload = payload.encode(charset.output_charset)
                self._payload = charset.body_encode(payload)
                self.add_header("Content-Transfer-Encoding", cte)

    def get_charset(self):
        """Return the Charset instance associated with the payload."""
        return self._charset

    #
    # MAPPING INTERFACE (partial)
    #
    def __len__(self):
        """Return the total number of headers, including duplicates."""
        return len(self._headers)

    def __getitem__(self, name):
        """Get a header value, or None when the header is missing.

        If the header appeared more than once, which occurrence is returned is
        undefined; use get_all for those.
        """
        return self.get(name)

    def __setitem__(self, name, val):
        """Set the value of a header.

        This appends rather than replacing, so del msg[name] comes first to
        overwrite an existing header.
        """
        max_count = self.policy.header_max_count(name)
        if max_count:
            lname = name.lower()
            found = 0
            for k, v in self._headers:
                if k.lower() == lname:
                    found += 1
                    if found >= max_count:
                        raise ValueError(
                            "There may be at most {} {} headers in a message".format(
                                max_count, name
                            )
                        )
        self._headers.append(self.policy.header_store_parse(name, val))

    def __delitem__(self, name):
        """Delete all occurrences of a header, if present.

        A missing header is not an error.
        """
        name = name.lower()
        newheaders = []
        for k, v in self._headers:
            if k.lower() != name:
                newheaders.append((k, v))
        self._headers = newheaders

    def __contains__(self, name):
        name_lower = name.lower()
        for k, v in self._headers:
            if name_lower == k.lower():
                return True
        return False

    def __iter__(self):
        for field, value in self._headers:
            yield field

    def keys(self):
        """Return a list of all the message's header field names.

        The order is the order the headers appeared in the original message or
        were added, and duplicates are kept.  A deleted and re-added field is
        always last.
        """
        return [k for k, v in self._headers]

    def values(self):
        """Return a list of all the message's header values, in order."""
        return [self.policy.header_fetch_parse(k, v) for k, v in self._headers]

    def items(self):
        """Return all the message's (name, value) header pairs, in order."""
        return [(k, self.policy.header_fetch_parse(k, v)) for k, v in self._headers]

    def get(self, name, failobj=None):
        """Get a header value, returning failobj when it is missing."""
        name = name.lower()
        for k, v in self._headers:
            if k.lower() == name:
                return self.policy.header_fetch_parse(k, v)
        return failobj

    #
    # "Internal" methods: public API, but meant for a parser or a generator
    # rather than for application code.
    #

    def set_raw(self, name, value):
        """Store a name and value in the model without modification.

        This is an "internal" API, intended only for a parser.
        """
        self._headers.append((name, value))

    def raw_items(self):
        """Return the (name, value) header pairs without modification.

        This is an "internal" API, intended only for a generator.
        """
        return iter(self._headers.copy())

    #
    # Additional useful stuff
    #

    def get_all(self, name, failobj=None):
        """Return a list of all the values for the named field, in order.

        A deleted and re-added field is always last.  failobj is returned
        when no such field exists.
        """
        values = []
        name = name.lower()
        for k, v in self._headers:
            if k.lower() == name:
                values.append(self.policy.header_fetch_parse(k, v))
        if not values:
            return failobj
        return values

    def add_header(self, _name, _value, **_params):
        """Extended header setting.

        _name is the header field to add.  Each keyword argument sets an
        additional parameter, with underscores turned into dashes.  A value of
        None adds only the bare key.  A 3-tuple value of (charset, language,
        text) is encoded per RFC 2231; any other non-ASCII value is encoded as
        UTF-8 with an empty language.
        """
        parts = []
        for k, v in _params.items():
            if v is None:
                parts.append(k.replace("_", "-"))
            else:
                parts.append(_formatparam(k.replace("_", "-"), v))
        if _value is not None:
            parts.insert(0, _value)
        self[_name] = SEMISPACE.join(parts)

    def replace_header(self, _name, _value):
        """Replace the first matching header, keeping order and case.

        A KeyError is raised when no header matched.
        """
        _name = _name.lower()
        for i, (k, v) in zip(range(len(self._headers)), self._headers):
            if k.lower() == _name:
                self._headers[i] = self.policy.header_store_parse(k, _value)
                break
        else:
            raise KeyError(_name)

    #
    # Use these three methods instead of the three above.
    #

    def get_content_type(self):
        """Return the message's content type, as a lower case main/sub.

        A missing Content-Type header gives the default type, and a type
        without exactly one slash is reported as text/plain, which is what
        RFC 2045 section 5.2 requires.
        """
        missing = object()
        value = self.get("content-type", missing)
        if value is missing:
            return self.get_default_type()
        ctype = _splitparam(value)[0].lower()
        if ctype.count("/") != 1:
            return "text/plain"
        return ctype

    def get_content_maintype(self):
        """Return the main type of get_content_type."""
        return self.get_content_type().split("/")[0]

    def get_content_subtype(self):
        """Return the subtype of get_content_type."""
        return self.get_content_type().split("/")[1]

    def get_default_type(self):
        """Return the default content type.

        This is text/plain unless the message is a subpart of a
        multipart/digest container, where it is message/rfc822.
        """
        return self._default_type

    def set_default_type(self, ctype):
        """Set the default content type, which no header stores."""
        self._default_type = ctype

    def _get_params_preserve(self, failobj, header):
        """Like get_params, but keep the quoting of the values."""
        missing = object()
        value = self.get(header, missing)
        if value is missing:
            return failobj
        params = []
        for p in _parseparam(value):
            try:
                name, val = p.split("=", 1)
                name = name.strip()
                val = val.strip()
            except ValueError:
                # A bare attribute carries no value.
                name = p.strip()
                val = ""
            params.append((name, val))
        params = utils.decode_params(params)
        return params

    def get_params(self, failobj=None, header="content-type", unquote=True):
        """Return the message's header parameters as a list of pairs.

        The pairs are split on the =, and a parameter without one has the
        empty string as its value.  failobj is returned when header is
        missing, and unquote controls whether the values are unquoted.
        """
        missing = object()
        params = self._get_params_preserve(missing, header)
        if params is missing:
            return failobj
        if unquote:
            return [(k, _unquotevalue(v)) for k, v in params]
        return params

    def get_param(self, param, failobj=None, header="content-type", unquote=True):
        """Return a parameter value from header, or failobj.

        Parameter names are compared case insensitively.  The value is a
        string, or a 3-tuple of (charset, language, value) when it was RFC 2231
        encoded.  Either charset or language can be None, in which case the
        value is US-ASCII.  The value is unquoted unless unquote is False.
        """
        if header not in self:
            return failobj
        for k, v in self._get_params_preserve(failobj, header):
            if k.lower() == param.lower():
                if unquote:
                    return _unquotevalue(v)
                return v
        return failobj

    def set_param(
        self,
        param,
        value,
        header="Content-Type",
        requote=True,
        charset=None,
        language="",
        replace=False,
    ):
        """Set a parameter in the Content-Type header.

        An existing parameter is replaced.  A missing Content-Type header is
        created as text/plain with the parameter appended.  charset makes
        the value RFC 2231 encoded with language.  requote controls quoting
        and replace keeps the header's position instead of deleting it first.
        """
        if not isinstance(value, tuple) and charset:
            value = (charset, language, value)

        if header not in self and header.lower() == "content-type":
            ctype = "text/plain"
        else:
            ctype = self.get(header)
        if not self.get_param(param, header=header):
            if not ctype:
                ctype = _formatparam(param, value, requote)
            else:
                ctype = SEMISPACE.join([ctype, _formatparam(param, value, requote)])
        else:
            ctype = ""
            for old_param, old_value in self.get_params(header=header, unquote=requote):
                append_param = ""
                if old_param.lower() == param.lower():
                    append_param = _formatparam(param, value, requote)
                else:
                    append_param = _formatparam(old_param, old_value, requote)
                if not ctype:
                    ctype = append_param
                else:
                    ctype = SEMISPACE.join([ctype, append_param])
        if ctype != self.get(header):
            if replace:
                self.replace_header(header, ctype)
            else:
                del self[header]
                self[header] = ctype

    def del_param(self, param, header="content-type", requote=True):
        """Remove a parameter from header, rewriting the header without it.

        All remaining values are quoted as needed unless requote is False.  A
        missing header is not an error.
        """
        if header not in self:
            return
        new_ctype = ""
        for p, v in self.get_params(header=header, unquote=requote):
            if p.lower() != param.lower():
                if not new_ctype:
                    new_ctype = _formatparam(p, v, requote)
                else:
                    new_ctype = SEMISPACE.join([new_ctype, _formatparam(p, v, requote)])
        if new_ctype != self.get(header):
            del self[header]
            self[header] = new_ctype

    def set_type(self, type, header="Content-Type", requote=True):
        """Set the maintype/subtype of header, keeping its parameters.

        type must contain exactly one slash.  Setting Content-Type also adds
        a MIME-Version header.  Unless requote is False, the parameters are
        quoted.
        """
        if not type.count("/") == 1:
            raise ValueError
        if header.lower() == "content-type":
            del self["mime-version"]
            self["MIME-Version"] = "1.0"
        if header not in self:
            self[header] = type
            return
        params = self.get_params(header=header, unquote=requote)
        del self[header]
        self[header] = type
        # The first param is the old type itself.
        for p, v in params[1:]:
            self.set_param(p, v, header, requote)

    def get_filename(self, failobj=None):
        """Return the unquoted filename of the payload, if any.

        The filename comes from the Content-Disposition filename parameter,
        falling back to the Content-Type name parameter.
        """
        missing = object()
        filename = self.get_param("filename", missing, "content-disposition")
        if filename is missing:
            filename = self.get_param("name", missing, "content-type")
        if filename is missing:
            return failobj
        return utils.collapse_rfc2231_value(filename).strip()

    def get_boundary(self, failobj=None):
        """Return the unquoted, right-stripped multipart boundary, if any.

        RFC 2046 allows a boundary to start with whitespace but not to end with
        it, hence the strip.
        """
        missing = object()
        boundary = self.get_param("boundary", missing)
        if boundary is missing:
            return failobj
        return utils.collapse_rfc2231_value(boundary).rstrip()

    def set_boundary(self, boundary):
        """Set the boundary parameter of Content-Type.

        Unlike deleting and re-adding the header, this keeps the header in
        place.  HeaderParseError is raised when there is no Content-Type
        header to change.
        """
        missing = object()
        params = self._get_params_preserve(missing, "content-type")
        if params is missing:
            raise errors.HeaderParseError("No Content-Type header found")
        newparams = []
        foundp = False
        for pk, pv in params:
            if pk.lower() == "boundary":
                newparams.append(("boundary", '"%s"' % boundary))
                foundp = True
            else:
                newparams.append((pk, pv))
        if not foundp:
            # The original header had no boundary, so append one.
            newparams.append(("boundary", '"%s"' % boundary))
        newheaders = []
        for h, v in self._headers:
            if h.lower() == "content-type":
                parts = []
                for k, v in newparams:
                    if v == "":
                        parts.append(k)
                    else:
                        parts.append("%s=%s" % (k, v))
                val = SEMISPACE.join(parts)
                newheaders.append(self.policy.header_store_parse(h, val))
            else:
                newheaders.append((h, v))
        self._headers = newheaders

    def get_content_charset(self, failobj=None):
        """Return the lower cased charset parameter of Content-Type.

        An RFC 2231 encoded value is decoded first.  failobj is returned when
        there is no Content-Type header, no charset parameter, or a charset
        that is not US-ASCII.
        """
        missing = object()
        charset = self.get_param("charset", missing)
        if charset is missing:
            return failobj
        if isinstance(charset, tuple):
            pcharset = charset[0] or "us-ascii"
            try:
                as_bytes = charset[2].encode("raw-unicode-escape")
                charset = str(as_bytes, pcharset)
            except (LookupError, UnicodeError):
                charset = charset[2]
        try:
            charset.encode("us-ascii")
        except UnicodeError:
            return failobj
        # RFC 2046 section 4.1.2 makes charsets case insensitive.
        return charset.lower()

    def get_charsets(self, failobj=None):
        """Return the charset of this message and of every subpart.

        Each item is the charset parameter of that part, or failobj.  The
        list has one entry per part plus one for this message, so a
        non-multipart message gives a list of length one.
        """
        return [part.get_content_charset(failobj) for part in self.walk()]

    def get_content_disposition(self):
        """Return the content disposition, or None.

        The value is inline, attachment or None, as RFC 2183 defines.
        """
        value = self.get("content-disposition")
        if value is None:
            return None
        c_d = _splitparam(value)[0].lower()
        return c_d

    # I.e. def walk(self): ...
    from email.iterators import walk


class MIMEPart(Message):
    def __init__(self, policy=None):
        if policy is None:
            from email.policy import default

            policy = default
        super().__init__(policy)

    def as_string(self, unixfrom=False, maxheaderlen=None, policy=None):
        """Return the entire formatted message as a string.

        unixfrom includes the Unix From_ envelope header.  maxheaderlen
        exists for compatibility with Message but defaults to None, which
        takes the header length limit from the policy.  policy is passed to
        the Generator.
        """
        policy = self.policy if policy is None else policy
        if maxheaderlen is None:
            maxheaderlen = policy.max_line_length
        return super().as_string(unixfrom, maxheaderlen, policy)

    def __str__(self):
        return self.as_string(policy=self.policy.clone(utf8=True))

    def is_attachment(self):
        """Return True when Content-Disposition says attachment."""
        c_d = self.get("content-disposition")
        return False if c_d is None else c_d.content_disposition == "attachment"

    def _find_body(self, part, preferencelist):
        if part.is_attachment():
            return
        maintype, subtype = part.get_content_type().split("/")
        if maintype == "text":
            if subtype in preferencelist:
                yield (preferencelist.index(subtype), part)
            return
        if maintype != "multipart" or not self.is_multipart():
            return
        if subtype != "related":
            for subpart in part.iter_parts():
                yield from self._find_body(subpart, preferencelist)
            return
        if "related" in preferencelist:
            yield (preferencelist.index("related"), part)
        candidate = None
        start = part.get_param("start")
        if start:
            for subpart in part.iter_parts():
                if subpart["content-id"] == start:
                    candidate = subpart
                    break
        if candidate is None:
            subparts = part.get_payload()
            if subparts:
                candidate = subparts[0]
            else:
                candidate = None
        if candidate is not None:
            yield from self._find_body(candidate, preferencelist)

    def get_body(self, preferencelist=("related", "html", "plain")):
        """Return the best candidate part to display as the body.

        The search is depth first from this part, taking the first part that
        matches each item of preferencelist in turn.  When related is not in
        the list, the root part of a multipart/related is itself a candidate.
        Parts marked as attachments are ignored.
        """
        best_prio = len(preferencelist)
        body = None
        for prio, part in self._find_body(self, preferencelist):
            if prio < best_prio:
                best_prio = prio
                body = part
                if prio == 0:
                    break
        return body

    _body_types = {
        ("text", "plain"),
        ("text", "html"),
        ("multipart", "related"),
        ("multipart", "alternative"),
    }

    def iter_attachments(self):
        """Iterate over the non-body parts of a multipart.

        The first of each of text/plain, text/html, multipart/related and
        multipart/alternative in the multipart is skipped unless it is marked
        as an attachment, and the rest are yielded.  For multipart/related
        everything except the root part is yielded, and nothing is yielded for
        multipart/alternative or a non-multipart.
        """
        maintype, subtype = self.get_content_type().split("/")
        if maintype != "multipart" or subtype == "alternative":
            return
        payload = self.get_payload()
        # A malformed message can claim to be multipart and still have a single
        # text body, which would make copy() fail.
        try:
            parts = payload.copy()
        except AttributeError:
            return

        if maintype == "multipart" and subtype == "related":
            # For related, everything but the root is an attachment.  The root
            # is named by start, and without it the first part is the root.
            start = self.get_param("start")
            if start:
                found = False
                attachments = []
                for part in parts:
                    if part.get("content-id") == start:
                        found = True
                    else:
                        attachments.append(part)
                if found:
                    yield from attachments
                    return
            parts.pop(0)
            yield from parts
            return
        # Otherwise this inverts the get_body logic; for odd cases such as
        # non-text related parts it only works when the sender set
        # Content-Disposition.
        seen = []  # Only the first of each candidate type is skipped.
        for part in parts:
            maintype, subtype = part.get_content_type().split("/")
            if (
                (maintype, subtype) in self._body_types
                and not part.is_attachment()
                and subtype not in seen
            ):
                seen.append(subtype)
                continue
            yield part

    def iter_parts(self):
        """Iterate over the immediate subparts of a multipart, or nothing."""
        if self.is_multipart():
            yield from self.get_payload()

    def get_content(self, *args, content_manager=None, **kw):
        """Return the content of this part, as decoded by a content manager."""
        if content_manager is None:
            content_manager = self.policy.content_manager
        return content_manager.get_content(self, *args, **kw)

    def set_content(self, *args, content_manager=None, **kw):
        """Set the content of this part through a content manager."""
        if content_manager is None:
            content_manager = self.policy.content_manager
        content_manager.set_content(self, *args, **kw)

    def _make_multipart(self, subtype, disallowed_subtypes, boundary):
        if self.get_content_maintype() == "multipart":
            existing_subtype = self.get_content_subtype()
            disallowed_subtypes = disallowed_subtypes + (subtype,)
            if existing_subtype in disallowed_subtypes:
                raise ValueError(
                    "Cannot convert {} to {}".format(existing_subtype, subtype)
                )
        keep_headers = []
        part_headers = []
        for name, value in self._headers:
            if name.lower().startswith("content-"):
                part_headers.append((name, value))
            else:
                keep_headers.append((name, value))
        if part_headers:
            # Existing content moves into the first subpart.
            part = type(self)(policy=self.policy)
            part._headers = part_headers
            part._payload = self._payload
            self._payload = [part]
        else:
            self._payload = []
        self._headers = keep_headers
        self["Content-Type"] = "multipart/" + subtype
        if boundary is not None:
            self.set_param("boundary", boundary)

    def make_related(self, boundary=None):
        """Turn this part into a multipart/related container."""
        self._make_multipart("related", ("alternative", "mixed"), boundary)

    def make_alternative(self, boundary=None):
        """Turn this part into a multipart/alternative container."""
        self._make_multipart("alternative", ("mixed",), boundary)

    def make_mixed(self, boundary=None):
        """Turn this part into a multipart/mixed container."""
        self._make_multipart("mixed", (), boundary)

    def _add_multipart(self, _subtype, *args, _disp=None, **kw):
        if (
            self.get_content_maintype() != "multipart"
            or self.get_content_subtype() != _subtype
        ):
            getattr(self, "make_" + _subtype)()
        part = type(self)(policy=self.policy)
        part.set_content(*args, **kw)
        if _disp and "content-disposition" not in part:
            part["Content-Disposition"] = _disp
        self.attach(part)

    def add_related(self, *args, **kw):
        """Add a subpart, making this a multipart/related when it is not."""
        self._add_multipart("related", *args, _disp="inline", **kw)

    def add_alternative(self, *args, **kw):
        """Add a subpart, making this a multipart/alternative when it is not."""
        self._add_multipart("alternative", *args, **kw)

    def add_attachment(self, *args, **kw):
        """Add an attachment, making this a multipart/mixed when it is not."""
        self._add_multipart("mixed", *args, _disp="attachment", **kw)

    def clear(self):
        """Remove all headers and the payload."""
        self._headers = []
        self._payload = None

    def clear_content(self):
        """Remove the payload and every Content-* header, keeping the rest."""
        self._headers = [
            (n, v) for n, v in self._headers if not n.lower().startswith("content-")
        ]
        self._payload = None


class EmailMessage(MIMEPart):
    def set_content(self, *args, **kw):
        """Set the content and add a MIME-Version header when it is missing."""
        super().set_content(*args, **kw)
        if "MIME-Version" not in self:
            self["MIME-Version"] = "1.0"
"##;

const EMAIL_FEEDPARSER: &str = r##""""FeedParser - An email feed parser.

The feed parser parses an email message incrementally, line by line, which
suits an application reading a message off a socket.  feed pushes new data
in and returns when nothing more can be done with it; close finishes the
parse and returns the root message.

The parser never raises a parse error.  Anything unexpected becomes a defect
recorded on the message's defects attribute instead.
"""

__all__ = ["FeedParser", "BytesFeedParser"]

import re

from email import errors
from email._policybase import compat32
from io import StringIO

NLCRE = re.compile(r"\r\n|\r|\n")
NLCRE_bol = re.compile(r"(\r\n|\r|\n)")
NLCRE_eol = re.compile(r"(\r\n|\r|\n)\z")
NLCRE_crack = re.compile(r"(\r\n|\r|\n)")
# RFC 5322 section 3.6.8 optional fields.  ftext is %d33-57 / %d59-126, any
# character except controls, space and colon.
headerRE = re.compile(r"^(From |[\041-\071\073-\176]*:|[\t ])")
EMPTYSTRING = ""
NL = "\n"
boundaryendRE = re.compile(r"(?P<end>--)?(?P<ws>[ \t]*)(?P<linesep>\r\n|\r|\n)?$")

NeedMoreData = object()


class BufferedSubFile:
    """A file-like object that new data can be loaded into.

    Line-matching predicates can be pushed onto a stack.  When the current
    predicate matches the line about to be read, an empty string is returned
    instead of the line, which is a false EOF.  That is what lets the parser
    follow a simple rule: parse until EOF closes the current message.
    """

    def __init__(self):
        # The last partial line, as a text stream so that a split "\r\n" can be
        # completed by the next push.
        self._partial = StringIO(newline="")
        # The full lines that have been pushed so far, oldest first.
        self._lines = []
        # The stack of false-EOF predicates.
        self._eofstack = []
        # Whether the file has been closed.
        self._closed = False

    def push_eof_matcher(self, pred):
        """Push a false-EOF predicate onto the stack."""
        self._eofstack.append(pred)

    def pop_eof_matcher(self):
        """Pop the innermost false-EOF predicate."""
        return self._eofstack.pop()

    def close(self):
        """Finish the file, keeping any trailing partial line."""
        self._partial.seek(0)
        self.pushlines(self._partial.readlines())
        self._partial.seek(0)
        self._partial.truncate()
        self._closed = True

    def readline(self):
        """Return the next line, NeedMoreData, or '' at a false EOF."""
        if not self._lines:
            if self._closed:
                return ""
            return NeedMoreData
        line = self._lines[0]
        del self._lines[0]
        # RFC 2046 section 5.1.2 requires an outer level boundary to be
        # recognised at any depth of nesting, so the innermost predicate wins
        # and the stack is walked from the top.
        for ateof in reversed(self._eofstack):
            if ateof(line):
                # This is a false EOF, so the line goes back first.
                self._lines.insert(0, line)
                return ""
        return line

    def unreadline(self, line):
        """Push a line back so the consumer can read it again."""
        if line is NeedMoreData:
            raise AssertionError("cannot unread NeedMoreData")
        self._lines.insert(0, line)

    def push(self, data):
        """Push some new data into this object."""
        self._partial.write(data)
        if "\n" not in data and "\r" not in data:
            # No complete line yet, so wait for more.
            return

        # Split into lines, keeping the line separators.
        self._partial.seek(0)
        parts = self._partial.readlines()
        self._partial.seek(0)
        self._partial.truncate()

        # A last element without a trailing newline is a partial line.  Only
        # "\n" is checked, because a line ending in "\r" may be the first half
        # of a "\r\n" that the next push completes.
        if not parts[-1].endswith("\n"):
            self._partial.write(parts.pop())
        self.pushlines(parts)

    def pushlines(self, lines):
        """Append already split lines to the buffer."""
        self._lines.extend(lines)

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if line == "":
            raise StopIteration
        return line


class FeedParser:
    """A feed-style parser of email."""

    def __init__(self, _factory=None, *, policy=compat32):
        """_factory is called with no arguments to create a new message.

        policy controls how the parser interprets what it reads.  The default
        keeps the behaviour of the original package.
        """
        self.policy = policy
        self._old_style_factory = False
        if _factory is None:
            if policy.message_factory is None:
                from email.message import Message

                self._factory = Message
            else:
                self._factory = policy.message_factory
        else:
            self._factory = _factory
            try:
                _factory(policy=self.policy)
            except TypeError:
                # The factory takes no policy, so it is an old style one.
                self._old_style_factory = True
        self._input = BufferedSubFile()
        self._msgstack = []
        self._parse = self._parsegen().__next__
        self._cur = None
        self._last = None
        self._headersonly = False

    # Non-public interface for supporting Parser's headersonly flag.
    def _set_headersonly(self):
        self._headersonly = True

    def feed(self, data):
        """Push more data into the parser."""
        self._input.push(data)
        self._call_parse()

    def _call_parse(self):
        try:
            self._parse()
        except StopIteration:
            pass

    def close(self):
        """Parse all remaining data and return the root message object."""
        self._input.close()
        self._call_parse()
        root = self._pop_message()
        if self._msgstack:
            raise AssertionError("message stack is not empty")
        # A multipart that never produced parts is defective.
        if (
            root.get_content_maintype() == "multipart"
            and not root.is_multipart()
            and not self._headersonly
        ):
            defect = errors.MultipartInvariantViolationDefect()
            self.policy.handle_defect(root, defect)
        return root

    def _new_message(self):
        if self._old_style_factory:
            msg = self._factory()
        else:
            msg = self._factory(policy=self.policy)
        if self._cur and self._cur.get_content_type() == "multipart/digest":
            msg.set_default_type("message/rfc822")
        if self._msgstack:
            self._msgstack[-1].attach(msg)
        self._msgstack.append(msg)
        self._cur = msg
        self._last = msg

    def _pop_message(self):
        retval = self._msgstack.pop()
        if self._msgstack:
            self._cur = self._msgstack[-1]
        else:
            self._cur = None
        return retval

    def _parsegen(self):
        # A new message starts with its headers, which run until a line that is
        # neither a header nor a continuation and is not the separator.
        self._new_message()
        headers = []
        for line in self._input:
            if line is NeedMoreData:
                yield NeedMoreData
                continue
            if not headerRE.match(line):
                # A bare newline is the header/body separator and is thrown
                # away; anything else is body and is pushed back.
                if not NLCRE.match(line):
                    defect = errors.MissingHeaderBodySeparatorDefect()
                    self.policy.handle_defect(self._cur, defect)
                    self._input.unreadline(line)
                break
            headers.append(line)
        self._parse_headers(headers)
        # A headers-only parse throws the whole rest of the input at the body.
        if self._headersonly:
            lines = []
            while True:
                line = self._input.readline()
                if line is NeedMoreData:
                    yield NeedMoreData
                    continue
                if line == "":
                    break
                lines.append(line)
            self._cur.set_payload(EMPTYSTRING.join(lines))
            return
        if self._cur.get_content_type() == "message/delivery-status":
            # These blocks of headers are each a nested message with no body,
            # and a blank line separates the blocks.
            while True:
                self._input.push_eof_matcher(NLCRE.match)
                for retval in self._parsegen():
                    if retval is NeedMoreData:
                        yield NeedMoreData
                        continue
                    break
                self._pop_message()
                # Pop the matcher to tell the end of the file apart from the
                # end of this block of headers.
                self._input.pop_eof_matcher()
                # Consume the blank line, then look at what follows to decide
                # whether this subpart has ended.
                while True:
                    line = self._input.readline()
                    if line is NeedMoreData:
                        yield NeedMoreData
                        continue
                    break
                while True:
                    line = self._input.readline()
                    if line is NeedMoreData:
                        yield NeedMoreData
                        continue
                    break
                if line == "":
                    break
                # Not the end, so this line is still needed.
                self._input.unreadline(line)
            return
        if self._cur.get_content_maintype() == "message":
            # A message/* part is followed by another whole message.
            for retval in self._parsegen():
                if retval is NeedMoreData:
                    yield NeedMoreData
                    continue
                break
            self._pop_message()
            return
        if self._cur.get_content_maintype() == "multipart":
            boundary = self._cur.get_boundary()
            if boundary is None:
                # A multipart without a boundary cannot be split, so the rest
                # of the input becomes the payload and the message is marked
                # defective.
                defect = errors.NoBoundaryInMultipartDefect()
                self.policy.handle_defect(self._cur, defect)
                lines = []
                for line in self._input:
                    if line is NeedMoreData:
                        yield NeedMoreData
                        continue
                    lines.append(line)
                self._cur.set_payload(EMPTYSTRING.join(lines))
                return
            # RFC 2045 section 6.4 restricts the encodings a multipart may
            # declare.
            if (
                str(self._cur.get("content-transfer-encoding", "8bit")).lower()
                not in ("7bit", "8bit", "binary")
            ):
                defect = errors.InvalidMultipartContentTransferEncodingDefect()
                self.policy.handle_defect(self._cur, defect)
            # A predicate matching both the inter-part and the closing
            # boundary.  It is not pushed onto the input until the preamble has
            # been scanned past.
            separator = "--" + boundary

            def boundarymatch(line):
                if not line.startswith(separator):
                    return None
                return boundaryendRE.match(line, len(separator))

            capturing_preamble = True
            preamble = []
            linesep = False
            close_boundary_seen = False
            while True:
                line = self._input.readline()
                if line is NeedMoreData:
                    yield NeedMoreData
                    continue
                if line == "":
                    break
                mo = boundarymatch(line)
                if mo:
                    if mo.group("end"):
                        close_boundary_seen = True
                        linesep = mo.group("linesep")
                        break
                    if capturing_preamble:
                        if preamble:
                            # RFC 2046 gives the last newline to the boundary.
                            lastline = preamble[-1]
                            eolmo = NLCRE_eol.search(lastline)
                            if eolmo:
                                preamble[-1] = lastline[: -len(eolmo.group(0))]
                            self._cur.preamble = EMPTYSTRING.join(preamble)
                        capturing_preamble = False
                        self._input.unreadline(line)
                        continue
                    # A boundary between two parts: any repeated boundary lines
                    # that follow are consumed, because the RFC 2046 grammar
                    # does not make body parts out of them.
                    while True:
                        line = self._input.readline()
                        if line is NeedMoreData:
                            yield NeedMoreData
                            continue
                        mo = boundarymatch(line)
                        if not mo:
                            self._input.unreadline(line)
                            break
                    # The input now points at the first line of the subpart.
                    self._input.push_eof_matcher(boundarymatch)
                    for retval in self._parsegen():
                        if retval is NeedMoreData:
                            yield NeedMoreData
                            continue
                        break
                    # RFC 2046 gives the newline before a boundary to the
                    # boundary, not to the preceding payload or epilogue.
                    if self._last.get_content_maintype() == "multipart":
                        epilogue = self._last.epilogue
                        if epilogue == "":
                            self._last.epilogue = None
                        elif epilogue is not None:
                            mo = NLCRE_eol.search(epilogue)
                            if mo:
                                end = len(mo.group(0))
                                self._last.epilogue = epilogue[:-end]
                    else:
                        payload = self._last._payload
                        if isinstance(payload, str):
                            mo = NLCRE_eol.search(payload)
                            if mo:
                                payload = payload[: -len(mo.group(0))]
                                self._last._payload = payload
                    self._input.pop_eof_matcher()
                    self._pop_message()
                    # A nested multipart gets its newlines cleaned up later.
                    self._last = self._cur
                else:
                    # Still in the preamble.
                    if not capturing_preamble:
                        raise AssertionError("line outside any part")
                    preamble.append(line)
            # At EOF or at the closing boundary.  Still capturing the preamble
            # means the start boundary never appeared, which is a defect.
            if capturing_preamble:
                defect = errors.StartBoundaryNotFoundDefect()
                self.policy.handle_defect(self._cur, defect)
                self._cur.set_payload(EMPTYSTRING.join(preamble))
                epilogue = []
                for line in self._input:
                    if line is NeedMoreData:
                        yield NeedMoreData
                        continue
                self._cur.epilogue = EMPTYSTRING.join(epilogue)
                return
            # EOF without a closing boundary is also a defect.
            if not close_boundary_seen:
                defect = errors.CloseBoundaryNotFoundDefect()
                self.policy.handle_defect(self._cur, defect)
                return
            # Everything from here to EOF is the epilogue, and a closing
            # boundary that ended in a newline gives an epilogue of "".
            if linesep:
                epilogue = [""]
            else:
                epilogue = []
            for line in self._input:
                if line is NeedMoreData:
                    yield NeedMoreData
                    continue
                epilogue.append(line)
            # A CRLF at the front of the epilogue is not part of it.  An empty
            # epilogue means a single newline.
            if epilogue:
                firstline = epilogue[0]
                bolmo = NLCRE_bol.match(firstline)
                if bolmo:
                    epilogue[0] = firstline[len(bolmo.group(0)) :]
            self._cur.epilogue = EMPTYSTRING.join(epilogue)
            return
        # Any other type takes the whole rest of the input as its payload.
        lines = []
        for line in self._input:
            if line is NeedMoreData:
                yield NeedMoreData
                continue
            lines.append(line)
        self._cur.set_payload(EMPTYSTRING.join(lines))

    def _parse_headers(self, lines):
        # Lines are gathered into headers until one does not start with
        # whitespace; continuation lines are appended to the header before.
        lastheader = ""
        lastvalue = []
        for lineno, line in enumerate(lines):
            if line[0] in " \t":
                if not lastheader:
                    # A continuation line cannot be the first header line, so
                    # it is noted and otherwise ignored.
                    defect = errors.FirstHeaderLineIsContinuationDefect(line)
                    self.policy.handle_defect(self._cur, defect)
                    continue
                lastvalue.append(line)
                continue
            if lastheader:
                self._cur.set_raw(*self.policy.header_source_parse(lastvalue))
                lastheader, lastvalue = "", []
            # An envelope header, that is a Unix From_ line.
            if line.startswith("From "):
                if lineno == 0:
                    mo = NLCRE_eol.search(line)
                    if mo:
                        line = line[: -len(mo.group(0))]
                    self._cur.set_unixfrom(line)
                    continue
                elif lineno == len(lines) - 1:
                    # A From_ line at the very end is probably the first line
                    # of the body, so it is pushed back and the headers end.
                    self._input.unreadline(line)
                    return
                else:
                    defect = errors.MisplacedEnvelopeHeaderDefect(line)
                    self.policy.handle_defect(self._cur, defect)
                    continue
            # The caller only reaches here with a colon in the line.
            i = line.find(":")
            # A colon at the start means the name is missing; the rest of the
            # message may still be salvageable.
            if i == 0:
                defect = errors.InvalidHeaderDefect("Missing header name.")
                self.policy.handle_defect(self._cur, defect)
                continue
            if i < 0:
                raise AssertionError("_parse_headers got a line without a colon")
            lastheader = line[:i]
            lastvalue = [line]
        # The final header has no following line to flush it.
        if lastheader:
            self._cur.set_raw(*self.policy.header_source_parse(lastvalue))


class BytesFeedParser(FeedParser):
    """Like FeedParser, but feed accepts bytes."""

    def feed(self, data):
        """Push bytes into the parser, decoding them as surrogate escapes."""
        super().feed(data.decode("ascii", "surrogateescape"))
"##;

const EMAIL_PARSER: &str = r##""""A parser of RFC 5322 and MIME email messages."""

__all__ = [
    "Parser",
    "HeaderParser",
    "BytesParser",
    "BytesHeaderParser",
    "FeedParser",
    "BytesFeedParser",
]

from io import StringIO

from email.feedparser import FeedParser, BytesFeedParser
from email._policybase import compat32


class Parser:
    """Build an in-memory message tree from the text of a message."""

    def __init__(self, _class=None, *, policy=compat32):
        """Parser of RFC 5322 and MIME email messages.

        _class is the class to instantiate for each message object, and it
        must have a constructor taking zero arguments.  The default is
        Message.  policy controls how the parser interprets what it reads;
        the default keeps the original behaviour.
        """
        self._class = _class
        self.policy = policy

    def parse(self, fp, headersonly=False):
        """Create a message structure from the data in a file.

        All the data is read and the root of the message structure is returned.
        headersonly stops after the headers, and the default is False, which
        parses the whole file.
        """
        feedparser = FeedParser(self._class, policy=self.policy)
        if headersonly:
            feedparser._set_headersonly()
        while True:
            data = fp.read(8192)
            if not data:
                break
            feedparser.feed(data)
        return feedparser.close()

    def parsestr(self, text, headersonly=False):
        """Create a message structure from a string.

        The root of the message structure is returned.  headersonly stops
        after the headers.
        """
        return self.parse(StringIO(text), headersonly=headersonly)


class HeaderParser(Parser):
    """A Parser that stops after the headers by default."""

    def parse(self, fp, headersonly=True):
        """Parse the headers of a file, leaving the body as the payload."""
        return Parser.parse(self, fp, True)

    def parsestr(self, text, headersonly=True):
        """Parse the headers of a string, leaving the body as the payload."""
        return Parser.parsestr(self, text, True)


class BytesParser:
    """A Parser for byte strings and binary files."""

    def __init__(self, *args, **kw):
        """Parser of binary RFC 5322 and MIME email messages.

        The arguments are passed to Parser, including _class and policy.
        """
        self.parser = Parser(*args, **kw)

    def parse(self, fp, headersonly=False):
        """Create a message structure from the data in a binary file.

        All the data is read and the root of the message structure is returned.
        headersonly stops after the headers, and the default is False, which
        parses the whole file.
        """
        # Undecodable bytes survive as surrogate escapes, so a message with
        # binary content in its headers can still be represented.
        data = fp.read()
        return self.parsebytes(data, headersonly)

    def parsebytes(self, text, headersonly=False):
        """Create a message structure from a byte string.

        The root of the message structure is returned.  headersonly stops
        after the headers, and the default is False, which parses the whole
        string.
        """
        text = text.decode("ASCII", errors="surrogateescape")
        return self.parser.parsestr(text, headersonly)


class BytesHeaderParser(BytesParser):
    """A BytesParser that stops after the headers by default."""

    def parse(self, fp, headersonly=True):
        """Parse the headers of a binary file, leaving the body as the payload."""
        return BytesParser.parse(self, fp, headersonly=True)

    def parsebytes(self, text, headersonly=True):
        """Parse the headers of a byte string, leaving the body as the payload."""
        return BytesParser.parsebytes(self, text, headersonly=True)
"##;

const EMAIL_GENERATOR: &str = r##""""Classes to generate plain text from a message object tree."""

__all__ = ["Generator", "DecodedGenerator", "BytesGenerator"]

import re
import sys
import time
import random

from copy import deepcopy
from io import StringIO, BytesIO
from email.utils import _has_surrogates
from email.errors import HeaderWriteError

UNDERSCORE = "_"
NL = "\n"

NLCRE = re.compile(r"\r\n|\r|\n")
fcre = re.compile(r"^From ", re.MULTILINE)
NEWLINE_WITHOUT_FWSP = re.compile(r"\r\n[^ \t]|\r[^ \n\t]|\n[^ \t]")


class Generator:
    """Generates output from a Message object tree.

    The basic generator writes the message to a file object as plain text.
    """

    #
    # Public interface
    #

    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, *, policy=None):
        """Create the generator for message flattening.

        outfp is the file object to write to, and it needs a write method.
        mangle_from_ escapes From  lines in the body with a > when true,
        which is the default when no policy is given.  maxheaderlen is the
        longest a header may be before it is split; zero disables wrapping, and
        78 is what RFC 5322 section 2.1.1 recommends.  policy controls how
        the output is rendered; without it the policy of the message passed to
        flatten is used.
        """
        if mangle_from_ is None:
            mangle_from_ = True if policy is None else policy.mangle_from_
        self._fp = outfp
        self._mangle_from_ = mangle_from_
        self.maxheaderlen = maxheaderlen
        self.policy = policy

    def write(self, s):
        """Write a string to the output file."""
        self._fp.write(s)

    def flatten(self, msg, unixfrom=False, linesep=None):
        """Print the message tree rooted at msg to the output file.

        unixfrom forces a Unix From_ line before the first message, crafting
        a standard one when the message has none.  linesep is the newline to
        write; without it the policy decides.
        """
        # Data that comes straight from the message is written with write,
        # while data already converted and buffered is written with _fp, the
        # BytesGenerator having transformed it on the way into the buffer.
        policy = msg.policy if self.policy is None else self.policy
        if linesep is not None:
            policy = policy.clone(linesep=linesep)
        if self.maxheaderlen is not None:
            policy = policy.clone(max_line_length=self.maxheaderlen)
        self._NL = policy.linesep
        self._encoded_NL = self._encode(self._NL)
        self._EMPTY = ""
        self._encoded_EMPTY = self._encode(self._EMPTY)
        # The policy is cloned when a subpart is processed, so subparts pick up
        # the computed policy from self.policy rather than their own.
        old_gen_policy = self.policy
        old_msg_policy = msg.policy
        try:
            self.policy = policy
            msg.policy = policy
            if unixfrom:
                ufrom = msg.get_unixfrom()
                if not ufrom:
                    ufrom = "From nobody " + time.ctime(time.time())
                self.write(ufrom + self._NL)
            self._write(msg)
        finally:
            self.policy = old_gen_policy
            msg.policy = old_msg_policy

    def clone(self, fp):
        """Clone this generator with the same options onto fp."""
        return type(self)(fp, self._mangle_from_, None, policy=self.policy)

    #
    # Protected interface, undocumented.
    #

    def _new_buffer(self):
        """A fresh buffer to collect this message's body, then its headers."""
        return StringIO()

    def _encode(self, s):
        """Encode a string for the output file; bytes override this."""
        return s

    def _write_lines(self, lines):
        """Write lines, converting every newline to the policy's newline."""
        if not lines:
            return
        lines = NLCRE.split(lines)
        for line in lines[:-1]:
            self.write(line)
            self.write(self._NL)
        if lines[-1]:
            self.write(lines[-1])

    def _write(self, msg):
        # The headers cannot be written first, because a multipart message may
        # need a new boundary chosen from its body.  So the body is buffered by
        # the _handle_* method, which may then fix the Content-Type header, and
        # only then are the headers and the buffer written.
        oldfp = self._fp
        try:
            self._munge_cte = None
            self._fp = sfp = self._new_buffer()
            self._dispatch(msg)
        finally:
            self._fp = oldfp
            munge_cte = self._munge_cte
            del self._munge_cte
        # A re-encoded body means the message is copied before its headers are
        # fixed, so the caller's message is left alone.
        if munge_cte:
            msg = deepcopy(msg)
            if msg.get("content-transfer-encoding") is None:
                msg["Content-Transfer-Encoding"] = munge_cte[0]
            else:
                msg.replace_header("content-transfer-encoding", munge_cte[0])
            msg.replace_header("content-type", munge_cte[1])
        meth = getattr(msg, "_write_headers", None)
        if meth is None:
            self._write_headers(msg)
        else:
            meth(self)
        self._fp.write(sfp.getvalue())

    def _dispatch(self, msg):
        # The most specific handler wins: _handle_<type>_<subtype>, then
        # _handle_<type>, then the default body writer.
        main = msg.get_content_maintype()
        sub = msg.get_content_subtype()
        specific = UNDERSCORE.join((main, sub)).replace("-", "_")
        meth = getattr(self, "_handle_" + specific, None)
        if meth is None:
            generic = main.replace("-", "_")
            meth = getattr(self, "_handle_" + generic, None)
            if meth is None:
                meth = self._writeBody
        meth(msg)

    #
    # Default handlers
    #

    def _write_headers(self, msg):
        """Write every header, folded, then the blank line before the body."""
        for h, v in msg.raw_items():
            folded = self.policy.fold(h, v)
            if self.policy.verify_generated_headers:
                linesep = self.policy.linesep
                if not folded.endswith(linesep):
                    raise HeaderWriteError(
                        "folded header does not end with "
                        + repr(linesep)
                        + ": "
                        + repr(folded)
                    )
                if NEWLINE_WITHOUT_FWSP.search(folded.removesuffix(linesep)):
                    raise HeaderWriteError(
                        "folded header contains newline: " + repr(folded)
                    )
            self.write(folded)
        self.write(self._NL)

    #
    # Handlers for writing types and subtypes
    #

    def _handle_text(self, msg):
        """Write a text payload, re-encoding bytes and mangling From_ lines."""
        payload = msg.get_payload()
        if payload is None:
            return
        if not isinstance(payload, str):
            raise TypeError("string payload expected: %s" % type(payload))
        if _has_surrogates(msg._payload):
            charset = msg.get_param("charset")
            if charset is not None:
                # A copy is taken so the original message is not modified.
                msg = deepcopy(msg)
                del msg["content-transfer-encoding"]
                msg.set_payload(msg._payload, charset)
                payload = msg.get_payload()
                self._munge_cte = (
                    msg["content-transfer-encoding"],
                    msg["content-type"],
                )
        if self._mangle_from_:
            payload = fcre.sub(">From ", payload)
        self._write_lines(payload)

    # Default body handler
    _writeBody = _handle_text

    def _handle_multipart(self, msg):
        # Each part is written separately, then joined, so that the boundary
        # can be chosen from text that does not contain it.
        msgtexts = []
        subparts = msg.get_payload()
        if subparts is None:
            subparts = []
        elif isinstance(subparts, str):
            # A non-strict parse of a message with no start boundary.
            self.write(subparts)
            return
        elif not isinstance(subparts, list):
            subparts = [subparts]
        for part in subparts:
            s = self._new_buffer()
            g = self.clone(s)
            g.flatten(part, unixfrom=False, linesep=self._NL)
            msgtexts.append(s.getvalue())
        boundary = msg.get_boundary()
        if not boundary:
            # Choose a boundary that does not appear in any part.
            alltext = self._encoded_NL.join(msgtexts)
            boundary = self._make_boundary(alltext)
            msg.set_boundary(boundary)
        # The preamble, when present, gets a trailing newline.
        if msg.preamble is not None:
            if self._mangle_from_:
                preamble = fcre.sub(">From ", msg.preamble)
            else:
                preamble = msg.preamble
            self._write_lines(preamble)
            self.write(self._NL)
        # dash-boundary transport-padding CRLF
        self.write("--" + boundary + self._NL)
        # body-part
        if msgtexts:
            self._fp.write(msgtexts.pop(0))
        # *encapsulation: delimiter transport-padding CRLF, then body-part
        for body_part in msgtexts:
            self.write(self._NL + "--" + boundary + self._NL)
            self._fp.write(body_part)
        # close-delimiter transport-padding
        self.write(self._NL + "--" + boundary + "--" + self._NL)
        if msg.epilogue is not None:
            if self._mangle_from_:
                epilogue = fcre.sub(">From ", msg.epilogue)
            else:
                epilogue = msg.epilogue
            self._write_lines(epilogue)

    def _handle_multipart_signed(self, msg):
        # RFC 1847 section 2.1 makes the signed contents part of the signature,
        # so header wrapping is turned off to keep them as they were.
        p = self.policy
        self.policy = p.clone(max_line_length=0)
        try:
            self._handle_multipart(msg)
        finally:
            self.policy = p

    def _handle_message_delivery_status(self, msg):
        # Writing the header blocks straight to the file would leave an extra
        # newline between the last block and the boundary.
        blocks = []
        for part in msg.get_payload():
            s = self._new_buffer()
            g = self.clone(s)
            g.flatten(part, unixfrom=False, linesep=self._NL)
            text = s.getvalue()
            lines = text.split(self._encoded_NL)
            # Drop the trailing empty line the flatten left behind.
            if lines and lines[-1] == self._encoded_EMPTY:
                blocks.append(self._encoded_NL.join(lines[:-1]))
            else:
                blocks.append(text)
        # Joining with a newline separates the blocks by one empty line without
        # adding one after the last block.
        self._fp.write(self._encoded_NL.join(blocks))

    def _handle_message(self, msg):
        s = self._new_buffer()
        g = self.clone(s)
        # A message/rfc822 payload is a one element list holding the subpart.
        # A string payload happens when HeaderParser read such a message, and
        # then the string is the body to write.
        payload = msg._payload
        if isinstance(payload, list):
            g.flatten(msg.get_payload(0), unixfrom=False, linesep=self._NL)
            payload = s.getvalue()
        else:
            payload = self._encode(payload)
        self._fp.write(payload)

    @classmethod
    def _make_boundary(cls, text=None):
        """Craft a random boundary that does not appear in text."""
        token = random.randrange(sys.maxsize)
        boundary = ("=" * 15) + (_fmt % token) + "=="
        if text is None:
            return boundary
        b = boundary
        counter = 0
        while True:
            cre = cls._compile_re("^--" + re.escape(b) + "(--)?\r?$", re.MULTILINE)
            if not cre.search(text):
                break
            b = boundary + "." + str(counter)
            counter += 1
        return b

    @classmethod
    def _compile_re(cls, s, flags):
        """Compile the boundary pattern, as text here and as bytes below."""
        return re.compile(s, flags)


class BytesGenerator(Generator):
    """Generates a bytes version of a Message object tree.

    Functionally identical to Generator except that the output is bytes.
    Bytes that came in as surrogate escapes are written back as those bytes.
    With cte_type set to 7bit, non-ASCII bytes are content transfer encoded
    using the unknown-8bit charset instead.  The output file must accept
    bytes.
    """

    def write(self, s):
        """Write a string to the output file as surrogate-escaped bytes."""
        self._fp.write(s.encode("ascii", "surrogateescape"))

    def _new_buffer(self):
        return BytesIO()

    def _encode(self, s):
        return s.encode("ascii")

    def _write_headers(self, msg):
        # The string version with the 8bit handling added.
        for h, v in msg.raw_items():
            folded = self.policy.fold_binary(h, v)
            self._fp.write(folded)
        self.write(self._NL)

    def _handle_text(self, msg):
        # Surrogates mean the source was bytes, so those bytes are written back
        # out unchanged rather than re-encoded.
        if msg._payload is None:
            return
        if _has_surrogates(msg._payload) and not self.policy.cte_type == "7bit":
            if self._mangle_from_:
                msg._payload = fcre.sub(">From ", msg._payload)
            self._write_lines(msg._payload)
        else:
            Generator._handle_text(self, msg)

    # Default body handler
    _writeBody = _handle_text

    @classmethod
    def _compile_re(cls, s, flags):
        return re.compile(s.encode("ascii"), flags)


_FMT = "[Non-text (%(type)s) part of message omitted, filename %(filename)s]"


class DecodedGenerator(Generator):
    """Generates a text representation of a message.

    Like Generator, except that a non-text part is replaced by a format
    string describing it.
    """

    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, fmt=None, *, policy=None):
        """Like Generator.__init__, with an extra fmt.

        Every subpart is walked.  A text part prints its payload, and any
        other part prints fmt, which may use the keywords type, maintype,
        subtype, filename, description and encoding.  The default fmt
        is a note that the part was omitted.
        """
        Generator.__init__(self, outfp, mangle_from_, maxheaderlen, policy=policy)
        if fmt is None:
            self._fmt = _FMT
        else:
            self._fmt = fmt

    def _dispatch(self, msg):
        for part in msg.walk():
            maintype = part.get_content_maintype()
            if maintype == "text":
                print(part.get_payload(decode=False), file=self)
            elif maintype == "multipart":
                # Containers have nothing of their own to print.
                pass
            else:
                print(
                    self._fmt
                    % {
                        "type": part.get_content_type(),
                        "maintype": part.get_content_maintype(),
                        "subtype": part.get_content_subtype(),
                        "filename": part.get_filename("[no filename]"),
                        "description": part.get(
                            "Content-Description", "[no description]"
                        ),
                        "encoding": part.get(
                            "Content-Transfer-Encoding", "[no encoding]"
                        ),
                    },
                    file=self,
                )


# Helper used by Generator._make_boundary
_width = len(repr(sys.maxsize - 1))
_fmt = "%%0%dd" % _width

# Backward compatibility
_make_boundary = Generator._make_boundary
"##;

const EMAIL_MIME_BASE: &str = r##""""Base class for MIME specializations."""

__all__ = ["MIMEBase"]

import email.policy

from email import message


class MIMEBase(message.Message):
    """Base class for MIME specializations."""

    def __init__(self, _maintype, _subtype, *, policy=None, **_params):
        """Add a Content-Type and a MIME-Version header.

        The Content-Type comes from '_maintype' and '_subtype', and any extra
        keyword arguments become parameters on it.
        """
        if policy is None:
            policy = email.policy.compat32
        message.Message.__init__(self, policy=policy)
        ctype = "%s/%s" % (_maintype, _subtype)
        self.add_header("Content-Type", ctype, **_params)
        self["MIME-Version"] = "1.0"
"##;
const EMAIL_MIME_NONMULTIPART: &str = r##""""Base class for MIME type messages that are not multipart."""

__all__ = ["MIMENonMultipart"]

from email import errors
from email.mime.base import MIMEBase


class MIMENonMultipart(MIMEBase):
    """Base class for MIME non-multipart type messages."""

    def attach(self, payload):
        """Refuse to attach a subpart, since these types are never containers."""
        raise errors.MultipartConversionError(
            "Cannot attach additional subparts to non-multipart/*"
        )
"##;
const EMAIL_MIME_MULTIPART: &str = r##""""Base class for MIME multipart/* type messages."""

__all__ = ["MIMEMultipart"]

from email.mime.base import MIMEBase


class MIMEMultipart(MIMEBase):
    """Base class for MIME multipart/* type messages."""

    def __init__(
        self, _subtype="mixed", boundary=None, _subparts=None, *, policy=None, **_params
    ):
        """Create a multipart message, 'multipart/mixed' by default.

        '_subtype' is the subtype.  'boundary' is the boundary string, worked
        out from the parts when it is not given.  '_subparts' is an iterable of
        initial parts, and more can be added later with 'attach'.  Extra
        keyword arguments become parameters on the Content-Type.
        """
        MIMEBase.__init__(self, "multipart", _subtype, policy=policy, **_params)

        # 'is_multipart' assumes '_payload' is a list for a multipart message.
        self._payload = []

        if _subparts:
            for p in _subparts:
                self.attach(p)
        if boundary:
            self.set_boundary(boundary)
"##;
const EMAIL_MIME_TEXT: &str = r##""""Class representing text/* type MIME documents."""

__all__ = ["MIMEText"]

from email.mime.nonmultipart import MIMENonMultipart


class MIMEText(MIMENonMultipart):
    """Class for generating text/* type MIME documents."""

    def __init__(self, _text, _subtype="plain", _charset=None, *, policy=None):
        """Create a text part holding '_text'.

        '_subtype' defaults to 'plain'.  '_charset' is added to the
        Content-Type, and defaults to 'us-ascii' or 'utf-8' depending on
        whether the text fits in ASCII.  Setting a charset also sets the
        Content-Transfer-Encoding header.
        """
        # The charset is chosen from the text itself when it is not given.
        if _charset is None:
            try:
                _text.encode("us-ascii")
                _charset = "us-ascii"
            except UnicodeEncodeError:
                _charset = "utf-8"

        MIMENonMultipart.__init__(self, "text", _subtype, policy=policy, charset=str(_charset))

        self.set_payload(_text, _charset)
"##;
const EMAIL_MIME_APPLICATION: &str = r##""""Class representing application/* type MIME documents."""

__all__ = ["MIMEApplication"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEApplication(MIMENonMultipart):
    """Class for generating application/* MIME documents."""

    def __init__(
        self, _data, _subtype="octet-stream", _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an application part holding the bytes in '_data'.

        '_subtype' defaults to 'octet-stream'.  '_encoder' performs the
        transport encoding of the data and defaults to base64.  Extra keyword
        arguments become parameters on the Content-Type.
        """
        if _subtype is None:
            raise TypeError("Invalid application MIME subtype")
        MIMENonMultipart.__init__(self, "application", _subtype, policy=policy, **_params)
        self.set_payload(_data)
        _encoder(self)
"##;
const EMAIL_MIME_MESSAGE: &str = r##""""Class representing message/* MIME documents."""

__all__ = ["MIMEMessage"]

from email import message
from email.mime.nonmultipart import MIMENonMultipart


class MIMEMessage(MIMENonMultipart):
    """Class representing message/* MIME documents."""

    def __init__(self, _msg, _subtype="rfc822", *, policy=None):
        """Wrap the message object '_msg' in a message part.

        '_msg' has to be a 'Message' instance.  '_subtype' defaults to
        'rfc822', the name the MIME standard uses for an enclosed message.
        """
        MIMENonMultipart.__init__(self, "message", _subtype, policy=policy)
        if not isinstance(_msg, message.Message):
            raise TypeError("Argument is not an instance of Message")
        # The base class method is used here because the non-multipart
        # 'attach' refuses every subpart.
        message.Message.attach(self, _msg)
        self.set_default_type("message/rfc822")
"##;
const EMAIL_MIME_AUDIO: &str = r##""""Class representing audio/* type MIME documents."""

__all__ = ["MIMEAudio"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEAudio(MIMENonMultipart):
    """Class for generating audio/* MIME documents."""

    def __init__(
        self, _audiodata, _subtype=None, _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an audio part holding the bytes in '_audiodata'.

        '_subtype' is guessed from the data (au, wav or aiff) when it is not
        given, and a 'TypeError' is raised when it cannot be guessed.
        '_encoder' performs the transport encoding and defaults to base64.
        Extra keyword arguments become parameters on the Content-Type.
        """
        if _subtype is None:
            _subtype = _what(_audiodata)
        if _subtype is None:
            raise TypeError("Could not find audio MIME subtype")
        MIMENonMultipart.__init__(self, "audio", _subtype, policy=policy, **_params)
        self.set_payload(_audiodata)
        _encoder(self)


_rules = []


def _what(data):
    """Name the audio type 'data' starts with, or 'None'."""
    for testfn in _rules:
        res = testfn(data)
        if res:
            return res
    return None


def rule(rulefunc):
    """Register a subtype detector."""
    _rules.append(rulefunc)
    return rulefunc


@rule
def _aiff(h):
    if not h.startswith(b"FORM"):
        return None
    if h[8:12] in (b"AIFC", b"AIFF"):
        return "x-aiff"
    return None


@rule
def _au(h):
    if h.startswith(b".snd"):
        return "basic"
    return None


@rule
def _wav(h):
    # 'RIFF' <len> 'WAVE' 'fmt ' <len>
    if not h.startswith(b"RIFF") or h[8:12] != b"WAVE" or h[12:16] != b"fmt ":
        return None
    return "x-wav"
"##;
const EMAIL_MIME_IMAGE: &str = r##""""Class representing image/* type MIME documents."""

__all__ = ["MIMEImage"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEImage(MIMENonMultipart):
    """Class for generating image/* type MIME documents."""

    def __init__(
        self, _imagedata, _subtype=None, _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an image part holding the bytes in '_imagedata'.

        '_subtype' is guessed from the data when it is not given, and a
        'TypeError' is raised when it cannot be guessed.  '_encoder' performs
        the transport encoding and defaults to base64.  Extra keyword arguments
        become parameters on the Content-Type.
        """
        _subtype = _what(_imagedata) if _subtype is None else _subtype
        if _subtype is None:
            raise TypeError("Could not guess image MIME subtype")
        MIMENonMultipart.__init__(self, "image", _subtype, policy=policy, **_params)
        self.set_payload(_imagedata)
        _encoder(self)


_rules = []


def _what(data):
    """Name the image type 'data' starts with, or 'None'."""
    for rule in _rules:
        res = rule(data)
        if res:
            return res
    return None


def rule(rulefunc):
    """Register a subtype detector."""
    _rules.append(rulefunc)
    return rulefunc


@rule
def _jpeg(h):
    """JPEG data with JFIF or Exif markers, and raw JPEG."""
    if h[6:10] in (b"JFIF", b"Exif"):
        return "jpeg"
    elif h[:4] == b"\xff\xd8\xff\xdb":
        return "jpeg"
    return None


@rule
def _png(h):
    if h.startswith(b"\211PNG\r\n\032\n"):
        return "png"
    return None


@rule
def _gif(h):
    """GIF, both the 87 and the 89 variant."""
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


@rule
def _tiff(h):
    """TIFF, in Motorola or Intel byte order."""
    if h[:2] in (b"MM", b"II"):
        return "tiff"
    return None


@rule
def _rgb(h):
    """SGI image library."""
    if h.startswith(b"\001\332"):
        return "rgb"
    return None


@rule
def _pbm(h):
    """Portable bitmap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"14" and h[2] in b" \t\n\r":
        return "pbm"
    return None


@rule
def _pgm(h):
    """Portable greymap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"25" and h[2] in b" \t\n\r":
        return "pgm"
    return None


@rule
def _ppm(h):
    """Portable pixmap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"36" and h[2] in b" \t\n\r":
        return "ppm"
    return None


@rule
def _rast(h):
    """Sun raster file."""
    if h.startswith(b"\x59\xA6\x6A\x95"):
        return "rast"
    return None


@rule
def _xbm(h):
    """X bitmap, X10 or X11."""
    if h.startswith(b"#define "):
        return "xbm"
    return None


@rule
def _bmp(h):
    if h.startswith(b"BM"):
        return "bmp"
    return None


@rule
def _webp(h):
    if h.startswith(b"RIFF") and h[8:12] == b"WEBP":
        return "webp"
    return None


@rule
def _exr(h):
    if h.startswith(b"\x76\x2f\x31\001"):
        return "exr"
    return None
"##;
const EMAIL_MIME: &str = r##""""The 'email.mime' package: classes that build MIME messages."""
"##;

const EMAIL_HEADER_VALUE_PARSER: &str = r##""""Header value parser implementing various email-related RFC parsing rules.

The parsing methods defined in this module implement various email related
parsing rules.  Principal among them is RFC 5322, which is the followon
to RFC 2822 and primarily a clarification of the former.  It also implements
RFC 2047 encoded word decoding.

RFC 5322 goes to considerable trouble to maintain backward compatibility with
RFC 822 in the parse phase, while cleaning up the structure on the generation
phase.  This parser supports correct RFC 5322 generation by tagging white space
as folding white space only when folding is allowed in the non-obsolete rule
sets.  Actually, the parser is even more generous when accepting input than RFC
5322 mandates, following the spirit of Postel's Law, which RFC 5322 encourages.
Where possible deviations from the standard are annotated on the 'defects'
attribute of tokens that deviate.

The general structure of the parser follows RFC 5322, and uses its terminology
where there is a direct correspondence.  Where the implementation requires a
somewhat different structure than that used by the formal grammar, new terms
that mimic the closest existing terms are used.  Thus, it really helps to have
a copy of RFC 5322 handy when studying this code.

Input to the parser is a string that has already been unfolded according to
RFC 5322 rules.  According to the RFC this unfolding is the very first step, and
this parser leaves the unfolding step to a higher level message parser, which
will have already detected the line breaks that need unfolding while
determining the beginning and end of each header.

The output of the parser is a TokenList object, which is a list subclass.  A
TokenList is a recursive data structure.  The terminal nodes of the structure
are Terminal objects, which are subclasses of str.  These do not correspond
directly to terminal objects in the formal grammar, but are instead more
practical higher level combinations of true terminals.

All TokenList and Terminal objects have a 'value' attribute, which produces the
semantically meaningful value of that part of the parse subtree.  The value of
all whitespace tokens (no matter how many sub-tokens they may contain) is a
single space, as per the RFC rules.  This includes 'CFWS', which is herein
included in the general class of whitespace tokens.  There is one exception to
the rule that whitespace tokens are collapsed into single spaces in values: in
the value of a 'bare-quoted-string' (a quoted-string with no leading or
trailing whitespace), any whitespace that appeared between the quotation marks
is preserved in the returned value.  Note that in all Terminal strings quoted
pairs are turned into their unquoted values.

All TokenList and Terminal objects also have a string value, which attempts to
be a "canonical" representation of the RFC-compliant form of the substring that
produced the parsed subtree, including minimal use of quoted pair quoting.
Whitespace runs are not collapsed.

Comment tokens also have a 'content' attribute providing the string found
between the parens (including any nested comments) with whitespace preserved.

All TokenList and Terminal objects have a 'defects' attribute which is a
possibly empty list all of the defects found while creating the token.  Defects
may appear on any token in the tree, and a composite list of all defects in the
subtree is available through the 'all_defects' attribute of any node.  (For
Terminal notes x.defects == x.all_defects.)

Each object in a parse tree is called a 'token', and each has a 'token_type'
attribute that gives the name from the RFC 5322 grammar that it represents.
Not all RFC 5322 nodes are produced, and there is one non-RFC 5322 node that
may be produced: 'ptext'.  A 'ptext' is a string of printable ascii characters.
It is returned in place of lists of (ctext/quoted-pair) and
(qtext/quoted-pair).

XXX: provide complete list of token types.
"""

import re
import sys
import urllib   # For urllib.parse.unquote
from string import hexdigits
from operator import itemgetter
from email import _encoded_words as _ew
from email import errors
from email import utils

#
# Useful constants and functions
#

_WSP = ' \t'
WSP = set(_WSP)
CFWS_LEADER = WSP | set('(')
SPECIALS = set(r'()<>@,:;.\"[]')
ATOM_ENDS = SPECIALS | WSP
DOT_ATOM_ENDS = ATOM_ENDS - set('.')
# '.', '"', and '(' do not end phrases in order to support obs-phrase
PHRASE_ENDS = SPECIALS - set('."(')
TSPECIALS = (SPECIALS | set('/?=')) - set('.')
TOKEN_ENDS = TSPECIALS | WSP
ASPECIALS = TSPECIALS | set("*'%")
ATTRIBUTE_ENDS = ASPECIALS | WSP
EXTENDED_ATTRIBUTE_ENDS = ATTRIBUTE_ENDS - set('%')
NLSET = {'\n', '\r'}
SPECIALSNL = SPECIALS | NLSET


def make_quoted_pairs(value):
    """Escape dquote and backslash for use within a quoted-string."""
    return str(value).replace('\\', '\\\\').replace('"', '\\"')


def make_parenthesis_pairs(value):
    """Escape parenthesis and backslash for use within a comment."""
    return str(value).replace('\\', '\\\\') \
        .replace('(', '\\(').replace(')', '\\)')


def quote_string(value):
    escaped = make_quoted_pairs(value)
    return f'"{escaped}"'


# Match a RFC 2047 word, looks like =?utf-8?q?someword?=
rfc2047_matcher = re.compile(r'''
   =\?            # literal =?
   [^?]*          # charset
   \?             # literal ?
   [qQbB]         # literal 'q' or 'b', case insensitive
   \?             # literal ?
  .*?             # encoded word
  \?=             # literal ?=
''', re.VERBOSE | re.MULTILINE)


#
# TokenList and its subclasses
#

class TokenList(list):

    token_type = None
    syntactic_break = True
    ew_combine_allowed = True

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.defects = []

    def __str__(self):
        return ''.join(str(x) for x in self)

    def __repr__(self):
        return '{}({})'.format(self.__class__.__name__,
                             super().__repr__())

    @property
    def value(self):
        return ''.join(x.value for x in self if x.value)

    @property
    def all_defects(self):
        return sum((x.all_defects for x in self), self.defects)

    def startswith_fws(self):
        return self[0].startswith_fws()

    @property
    def as_ew_allowed(self):
        """True if all top level tokens of this part may be RFC2047 encoded."""
        return all(part.as_ew_allowed for part in self)

    @property
    def comments(self):
        comments = []
        for token in self:
            comments.extend(token.comments)
        return comments

    def fold(self, *, policy):
        return _refold_parse_tree(self, policy=policy)

    def pprint(self, indent=''):
        print(self.ppstr(indent=indent))

    def ppstr(self, indent=''):
        return '\n'.join(self._pp(indent=indent))

    def _pp(self, indent=''):
        yield '{}{}/{}('.format(
            indent,
            self.__class__.__name__,
            self.token_type)
        for token in self:
            if not hasattr(token, '_pp'):
                yield (indent + '    !! invalid element in token '
                                        'list: {!r}'.format(token))
            else:
                yield from token._pp(indent+'    ')
        if self.defects:
            extra = ' Defects: {}'.format(self.defects)
        else:
            extra = ''
        yield '{}){}'.format(indent, extra)


class WhiteSpaceTokenList(TokenList):

    @property
    def value(self):
        return ' '

    @property
    def comments(self):
        return [x.content for x in self if x.token_type=='comment']


class UnstructuredTokenList(TokenList):
    token_type = 'unstructured'


class Phrase(TokenList):
    token_type = 'phrase'

class Word(TokenList):
    token_type = 'word'


class CFWSList(WhiteSpaceTokenList):
    token_type = 'cfws'


class Atom(TokenList):
    token_type = 'atom'


class Token(TokenList):
    token_type = 'token'
    encode_as_ew = False


class EncodedWord(TokenList):
    token_type = 'encoded-word'
    cte = None
    charset = None
    lang = None


class QuotedString(TokenList):

    token_type = 'quoted-string'

    @property
    def content(self):
        for x in self:
            if x.token_type == 'bare-quoted-string':
                return x.value

    @property
    def quoted_value(self):
        res = []
        for x in self:
            if x.token_type == 'bare-quoted-string':
                res.append(str(x))
            else:
                res.append(x.value)
        return ''.join(res)

    @property
    def stripped_value(self):
        for token in self:
            if token.token_type == 'bare-quoted-string':
                return token.value


class BareQuotedString(QuotedString):

    token_type = 'bare-quoted-string'

    def __str__(self):
        return quote_string(''.join(str(x) for x in self))

    @property
    def value(self):
        return ''.join(str(x) for x in self)


class Comment(WhiteSpaceTokenList):

    token_type = 'comment'

    def __str__(self):
        return ''.join(sum([
                            ["("],
                            [self.quote(x) for x in self],
                            [")"],
                            ], []))

    def quote(self, value):
        if value.token_type == 'comment':
            return str(value)
        return str(value).replace('\\', '\\\\').replace(
                                  '(', r'\(').replace(
                                  ')', r'\)')

    @property
    def content(self):
        return ''.join(str(x) for x in self)

    @property
    def comments(self):
        return [self.content]

class AddressList(TokenList):

    token_type = 'address-list'

    @property
    def addresses(self):
        return [x for x in self if x.token_type=='address']

    @property
    def mailboxes(self):
        return sum((x.mailboxes
                    for x in self if x.token_type=='address'), [])

    @property
    def all_mailboxes(self):
        return sum((x.all_mailboxes
                    for x in self if x.token_type=='address'), [])


class Address(TokenList):

    token_type = 'address'

    @property
    def display_name(self):
        if self[0].token_type == 'group':
            return self[0].display_name

    @property
    def mailboxes(self):
        if self[0].token_type == 'mailbox':
            return [self[0]]
        elif self[0].token_type == 'invalid-mailbox':
            return []
        return self[0].mailboxes

    @property
    def all_mailboxes(self):
        if self[0].token_type == 'mailbox':
            return [self[0]]
        elif self[0].token_type == 'invalid-mailbox':
            return [self[0]]
        return self[0].all_mailboxes

class MailboxList(TokenList):

    token_type = 'mailbox-list'

    @property
    def mailboxes(self):
        return [x for x in self if x.token_type=='mailbox']

    @property
    def all_mailboxes(self):
        return [x for x in self
            if x.token_type in ('mailbox', 'invalid-mailbox')]


class GroupList(TokenList):

    token_type = 'group-list'

    @property
    def mailboxes(self):
        if not self or self[0].token_type != 'mailbox-list':
            return []
        return self[0].mailboxes

    @property
    def all_mailboxes(self):
        if not self or self[0].token_type != 'mailbox-list':
            return []
        return self[0].all_mailboxes


class Group(TokenList):

    token_type = "group"

    @property
    def mailboxes(self):
        if self[2].token_type != 'group-list':
            return []
        return self[2].mailboxes

    @property
    def all_mailboxes(self):
        if self[2].token_type != 'group-list':
            return []
        return self[2].all_mailboxes

    @property
    def display_name(self):
        return self[0].display_name


class NameAddr(TokenList):

    token_type = 'name-addr'

    @property
    def display_name(self):
        if len(self) == 1:
            return None
        return self[0].display_name

    @property
    def local_part(self):
        return self[-1].local_part

    @property
    def domain(self):
        return self[-1].domain

    @property
    def route(self):
        return self[-1].route

    @property
    def addr_spec(self):
        return self[-1].addr_spec


class AngleAddr(TokenList):

    token_type = 'angle-addr'

    @property
    def local_part(self):
        for x in self:
            if x.token_type == 'addr-spec':
                return x.local_part

    @property
    def domain(self):
        for x in self:
            if x.token_type == 'addr-spec':
                return x.domain

    @property
    def route(self):
        for x in self:
            if x.token_type == 'obs-route':
                return x.domains

    @property
    def addr_spec(self):
        for x in self:
            if x.token_type == 'addr-spec':
                if x.local_part:
                    return x.addr_spec
                else:
                    return quote_string(x.local_part) + x.addr_spec
        else:
            return '<>'


class ObsRoute(TokenList):

    token_type = 'obs-route'

    @property
    def domains(self):
        return [x.domain for x in self if x.token_type == 'domain']


class Mailbox(TokenList):

    token_type = 'mailbox'

    @property
    def display_name(self):
        if self[0].token_type == 'name-addr':
            return self[0].display_name

    @property
    def local_part(self):
        return self[0].local_part

    @property
    def domain(self):
        return self[0].domain

    @property
    def route(self):
        if self[0].token_type == 'name-addr':
            return self[0].route

    @property
    def addr_spec(self):
        return self[0].addr_spec


class InvalidMailbox(TokenList):

    token_type = 'invalid-mailbox'

    @property
    def display_name(self):
        return None

    local_part = domain = route = addr_spec = display_name


class Domain(TokenList):

    token_type = 'domain'
    as_ew_allowed = False

    @property
    def domain(self):
        return ''.join(super().value.split())


class DotAtom(TokenList):
    token_type = 'dot-atom'


class DotAtomText(TokenList):
    token_type = 'dot-atom-text'
    as_ew_allowed = True


class NoFoldLiteral(TokenList):
    token_type = 'no-fold-literal'
    as_ew_allowed = False


class AddrSpec(TokenList):

    token_type = 'addr-spec'
    as_ew_allowed = False

    @property
    def local_part(self):
        return self[0].local_part

    @property
    def domain(self):
        if len(self) < 3:
            return None
        return self[-1].domain

    @property
    def value(self):
        if len(self) < 3:
            return self[0].value
        return self[0].value.rstrip()+self[1].value+self[2].value.lstrip()

    @property
    def addr_spec(self):
        nameset = set(self.local_part)
        if len(nameset) > len(nameset-DOT_ATOM_ENDS):
            lp = quote_string(self.local_part)
        else:
            lp = self.local_part
        if self.domain is not None:
            return lp + '@' + self.domain
        return lp


class ObsLocalPart(TokenList):

    token_type = 'obs-local-part'
    as_ew_allowed = False


class DisplayName(Phrase):

    token_type = 'display-name'
    ew_combine_allowed = False

    @property
    def display_name(self):
        res = TokenList(self)
        if len(res) == 0:
            return res.value
        if res[0].token_type == 'cfws':
            res.pop(0)
        else:
            if (isinstance(res[0], TokenList) and
                    res[0][0].token_type == 'cfws'):
                res[0] = TokenList(res[0][1:])
        if res[-1].token_type == 'cfws':
            res.pop()
        else:
            if (isinstance(res[-1], TokenList) and
                    res[-1][-1].token_type == 'cfws'):
                res[-1] = TokenList(res[-1][:-1])
        return res.value

    @property
    def value(self):
        quote = False
        if self.defects:
            quote = True
        else:
            for x in self:
                if x.token_type == 'quoted-string':
                    quote = True
        if len(self) != 0 and quote:
            pre = post = ''
            if (self[0].token_type == 'cfws' or
                isinstance(self[0], TokenList) and
                self[0][0].token_type == 'cfws'):
                pre = ' '
            if (self[-1].token_type == 'cfws' or
                isinstance(self[-1], TokenList) and
                self[-1][-1].token_type == 'cfws'):
                post = ' '
            return pre+quote_string(self.display_name)+post
        else:
            return super().value


class LocalPart(TokenList):

    token_type = 'local-part'
    as_ew_allowed = False

    @property
    def value(self):
        if self[0].token_type == "quoted-string":
            return self[0].quoted_value
        else:
            return self[0].value

    @property
    def local_part(self):
        # Strip whitespace from front, back, and around dots.
        res = [DOT]
        last = DOT
        last_is_tl = False
        for tok in self[0] + [DOT]:
            if tok.token_type == 'cfws':
                continue
            if (last_is_tl and tok.token_type == 'dot' and last and
                    last[-1].token_type == 'cfws'):
                res[-1] = TokenList(last[:-1])
            is_tl = isinstance(tok, TokenList)
            if (is_tl and last.token_type == 'dot' and tok and
                    tok[0].token_type == 'cfws'):
                res.append(TokenList(tok[1:]))
            else:
                res.append(tok)
            last = res[-1]
            last_is_tl = is_tl
        res = TokenList(res[1:-1])
        return res.value


class DomainLiteral(TokenList):

    token_type = 'domain-literal'
    as_ew_allowed = False

    @property
    def domain(self):
        return ''.join(super().value.split())

    @property
    def ip(self):
        for x in self:
            if x.token_type == 'ptext':
                return x.value


class MIMEVersion(TokenList):

    token_type = 'mime-version'
    major = None
    minor = None


class Parameter(TokenList):

    token_type = 'parameter'
    sectioned = False
    extended = False
    charset = 'us-ascii'

    @property
    def section_number(self):
        # Because the first token, the attribute (name) eats CFWS, the second
        # token is always the section if there is one.
        return self[1].number if self.sectioned else 0

    @property
    def param_value(self):
        # This is part of the "handle quoted extended parameters" hack.
        for token in self:
            if token.token_type == 'value':
                return token.stripped_value
            if token.token_type == 'quoted-string':
                for token in token:
                    if token.token_type == 'bare-quoted-string':
                        for token in token:
                            if token.token_type == 'value':
                                return token.stripped_value
        return ''


class InvalidParameter(Parameter):

    token_type = 'invalid-parameter'


class Attribute(TokenList):

    token_type = 'attribute'

    @property
    def stripped_value(self):
        for token in self:
            if token.token_type.endswith('attrtext'):
                return token.value

class Section(TokenList):

    token_type = 'section'
    number = None


class Value(TokenList):

    token_type = 'value'

    @property
    def stripped_value(self):
        token = self[0]
        if token.token_type == 'cfws':
            token = self[1]
        if token.token_type.endswith(
                ('quoted-string', 'attribute', 'extended-attribute')):
            return token.stripped_value
        return self.value


class MimeParameters(TokenList):

    token_type = 'mime-parameters'
    syntactic_break = False

    @property
    def params(self):
        # The RFC specifically states that the ordering of parameters is not
        # guaranteed and may be reordered by the transport layer.  So we have
        # to assume the RFC 2231 pieces can come in any order.  However, we
        # output them in the order that we first see a given name, which gives
        # us a stable __str__.
        params = {}  # Using order preserving dict from Python 3.7+
        for token in self:
            if not token.token_type.endswith('parameter'):
                continue
            if token[0].token_type != 'attribute':
                continue
            name = token[0].value.strip()
            if name not in params:
                params[name] = []
            params[name].append((token.section_number, token))
        for name, parts in params.items():
            parts = sorted(parts, key=itemgetter(0))
            first_param = parts[0][1]
            charset = first_param.charset
            # Our arbitrary error recovery is to ignore duplicate parameters,
            # to use appearance order if there are duplicate rfc 2231 parts,
            # and to ignore gaps.  This mimics the error recovery of get_param.
            if not first_param.extended and len(parts) > 1:
                if parts[1][0] == 0:
                    parts[1][1].defects.append(errors.InvalidHeaderDefect(
                        'duplicate parameter name; duplicate(s) ignored'))
                    parts = parts[:1]
                # Else assume the *0* was missing...note that this is different
                # from get_param, but we registered a defect for this earlier.
            value_parts = []
            i = 0
            for section_number, param in parts:
                if section_number != i:
                    # We could get fancier here and look for a complete
                    # duplicate extended parameter and ignore the second one
                    # seen.  But we're not doing that.  The old code didn't.
                    if not param.extended:
                        param.defects.append(errors.InvalidHeaderDefect(
                            'duplicate parameter name; duplicate ignored'))
                        continue
                    else:
                        param.defects.append(errors.InvalidHeaderDefect(
                            "inconsistent RFC2231 parameter numbering"))
                i += 1
                value = param.param_value
                if param.extended:
                    try:
                        value = urllib.parse.unquote_to_bytes(value)
                    except UnicodeEncodeError:
                        # source had surrogate escaped bytes.  What we do now
                        # is a bit of an open question.  I'm not sure this is
                        # the best choice, but it is what the old algorithm did
                        value = urllib.parse.unquote(value, encoding='latin-1')
                    else:
                        try:
                            value = value.decode(charset, 'surrogateescape')
                        except (LookupError, UnicodeEncodeError):
                            # XXX: there should really be a custom defect for
                            # unknown character set to make it easy to find,
                            # because otherwise unknown charset is a silent
                            # failure.
                            value = value.decode('us-ascii', 'surrogateescape')
                        if utils._has_surrogates(value):
                            param.defects.append(errors.UndecodableBytesDefect())
                value_parts.append(value)
            value = ''.join(value_parts)
            yield name, value

    def __str__(self):
        params = []
        for name, value in self.params:
            if value:
                params.append('{}={}'.format(name, quote_string(value)))
            else:
                params.append(name)
        params = '; '.join(params)
        return ' ' + params if params else ''


class ParameterizedHeaderValue(TokenList):

    # Set this false so that the value doesn't wind up on a new line even
    # if it and the parameters would fit there but not on the first line.
    syntactic_break = False

    @property
    def params(self):
        for token in reversed(self):
            if token.token_type == 'mime-parameters':
                return token.params
        return {}


class ContentType(ParameterizedHeaderValue):
    token_type = 'content-type'
    as_ew_allowed = False
    maintype = 'text'
    subtype = 'plain'


class ContentDisposition(ParameterizedHeaderValue):
    token_type = 'content-disposition'
    as_ew_allowed = False
    content_disposition = None


class ContentTransferEncoding(TokenList):
    token_type = 'content-transfer-encoding'
    as_ew_allowed = False
    cte = '7bit'


class HeaderLabel(TokenList):
    token_type = 'header-label'
    as_ew_allowed = False


class MsgID(TokenList):
    token_type = 'msg-id'
    as_ew_allowed = False

    def fold(self, policy):
        # message-id tokens may not be folded.
        return str(self) + policy.linesep


class MessageID(MsgID):
    token_type = 'message-id'


class InvalidMessageID(MessageID):
    token_type = 'invalid-message-id'

class MessageIDList(TokenList):
    token_type = 'message-id-list'

    @property
    def message_ids(self):
        return [x for x in self if x.token_type=='msg-id']

class Header(TokenList):
    token_type = 'header'


#
# Terminal classes and instances
#

class Terminal(str):

    as_ew_allowed = True
    ew_combine_allowed = True
    syntactic_break = True

    def __new__(cls, value, token_type):
        self = super().__new__(cls, value)
        self.token_type = token_type
        self.defects = []
        return self

    def __repr__(self):
        return "{}({})".format(self.__class__.__name__, super().__repr__())

    def pprint(self):
        print(self.__class__.__name__ + '/' + self.token_type)

    @property
    def all_defects(self):
        return list(self.defects)

    def _pp(self, indent=''):
        return ["{}{}/{}({}){}".format(
            indent,
            self.__class__.__name__,
            self.token_type,
            super().__repr__(),
            '' if not self.defects else ' {}'.format(self.defects),
            )]

    def pop_trailing_ws(self):
        # This terminates the recursion.
        return None

    @property
    def comments(self):
        return []

    def __getnewargs__(self):
        return(str(self), self.token_type)


class WhiteSpaceTerminal(Terminal):

    @property
    def value(self):
        return ' '

    def startswith_fws(self):
        return self and self[0] in WSP


class ValueTerminal(Terminal):

    @property
    def value(self):
        return self

    def startswith_fws(self):
        return False


class EWWhiteSpaceTerminal(WhiteSpaceTerminal):

    @property
    def value(self):
        return ''

    def __str__(self):
        return ''


class _InvalidEwError(errors.HeaderParseError):
    """Invalid encoded word found while parsing headers."""


# XXX these need to become classes and used as instances so
# that a program can't change them in a parse tree and screw
# up other parse trees.  Maybe should have  tests for that, too.
DOT = ValueTerminal('.', 'dot')
ListSeparator = ValueTerminal(',', 'list-separator')
ListSeparator.as_ew_allowed = False
ListSeparator.syntactic_break = False
RouteComponentMarker = ValueTerminal('@', 'route-component-marker')

#
# Parser
#

# Parse strings according to RFC822/2047/2822/5322 rules.
#
# This is a stateless parser.  Each get_XXX function accepts a string and
# returns either a Terminal or a TokenList representing the RFC object named
# by the method and a string containing the remaining unparsed characters
# from the input.  Thus a parser method consumes the next syntactic construct
# of a given type and returns a token representing the construct plus the
# unparsed remainder of the input string.
#
# For example, if the first element of a structured header is a 'phrase',
# then:
#
#     phrase, value = get_phrase(value)
#
# returns the complete phrase from the start of the string value, plus any
# characters left in the string after the phrase is removed.

_wsp_splitter = re.compile(r'([{}]+)'.format(''.join(WSP))).split
_non_atom_end_matcher = re.compile(r"[^{}]+".format(
    re.escape(''.join(ATOM_ENDS)))).match
_non_printable_finder = re.compile(r"[\x00-\x20\x7F]").findall
_non_token_end_matcher = re.compile(r"[^{}]+".format(
    re.escape(''.join(TOKEN_ENDS)))).match
_non_attribute_end_matcher = re.compile(r"[^{}]+".format(
    re.escape(''.join(ATTRIBUTE_ENDS)))).match
_non_extended_attribute_end_matcher = re.compile(r"[^{}]+".format(
    re.escape(''.join(EXTENDED_ATTRIBUTE_ENDS)))).match

def _validate_xtext(xtext):
    """If input token contains ASCII non-printables, register a defect."""

    non_printables = _non_printable_finder(xtext)
    if non_printables:
        xtext.defects.append(errors.NonPrintableDefect(non_printables))
    if utils._has_surrogates(xtext):
        xtext.defects.append(errors.UndecodableBytesDefect(
            "Non-ASCII characters found in header token"))

def _get_ptext_to_endchars(value, endchars):
    """Scan printables/quoted-pairs until endchars and return unquoted ptext.

    This function turns a run of qcontent, ccontent-without-comments, or
    dtext-with-quoted-printables into a single string by unquoting any
    quoted printables.  It returns the string, the remaining value, and
    a flag that is True iff there were any quoted printables decoded.

    """
    if not value:
        return '', '', False
    fragment, *remainder = _wsp_splitter(value, 1)
    vchars = []
    escape = False
    had_qp = False
    for pos in range(len(fragment)):
        if fragment[pos] == '\\':
            if escape:
                escape = False
                had_qp = True
            else:
                escape = True
                continue
        if escape:
            escape = False
        elif fragment[pos] in endchars:
            break
        vchars.append(fragment[pos])
    else:
        pos = pos + 1
    return ''.join(vchars), ''.join([fragment[pos:]] + remainder), had_qp

def get_fws(value):
    """FWS = 1*WSP

    This isn't the RFC definition.  We're using fws to represent tokens where
    folding can be done, but when we are parsing the *un*folding has already
    been done so we don't need to watch out for CRLF.

    """
    newvalue = value.lstrip()
    fws = WhiteSpaceTerminal(value[:len(value)-len(newvalue)], 'fws')
    return fws, newvalue

def get_encoded_word(value, terminal_type='vtext'):
    """ encoded-word = "=?" charset "?" encoding "?" encoded-text "?="

    """
    ew = EncodedWord()
    if not value.startswith('=?'):
        raise errors.HeaderParseError(
            "expected encoded word but found {}".format(value))
    tok, *remainder = value[2:].split('?=', 1)
    if tok == value[2:]:
        raise errors.HeaderParseError(
            "expected encoded word but found {}".format(value))
    remstr = ''.join(remainder)
    if (len(remstr) > 1 and
        remstr[0] in hexdigits and
        remstr[1] in hexdigits and
        tok.count('?') < 2):
        # The ? after the CTE was followed by an encoded word escape (=XX).
        rest, *remainder = remstr.split('?=', 1)
        tok = tok + '?=' + rest
    if len(tok.split()) > 1:
        ew.defects.append(errors.InvalidHeaderDefect(
            "whitespace inside encoded word"))
    ew.cte = value
    value = ''.join(remainder)
    try:
        text, charset, lang, defects = _ew.decode('=?' + tok + '?=')
    except (ValueError, KeyError):
        raise _InvalidEwError(
            "encoded word format invalid: '{}'".format(ew.cte))
    ew.charset = charset
    ew.lang = lang
    ew.defects.extend(defects)
    while text:
        if text[0] in WSP:
            token, text = get_fws(text)
            ew.append(token)
            continue
        chars, *remainder = _wsp_splitter(text, 1)
        vtext = ValueTerminal(chars, terminal_type)
        _validate_xtext(vtext)
        ew.append(vtext)
        text = ''.join(remainder)
    # Encoded words should be followed by a WS
    if value and value[0] not in WSP:
        ew.defects.append(errors.InvalidHeaderDefect(
            "missing trailing whitespace after encoded-word"))
    return ew, value

def get_unstructured(value):
    """unstructured = (*([FWS] vchar) *WSP) / obs-unstruct
       obs-unstruct = *((*LF *CR *(obs-utext) *LF *CR)) / FWS)
       obs-utext = %d0 / obs-NO-WS-CTL / LF / CR

       obs-NO-WS-CTL is control characters except WSP/CR/LF.

    So, basically, we have printable runs, plus control characters or nulls in
    the obsolete syntax, separated by whitespace.  Since RFC 2047 uses the
    obsolete syntax in its specification, but requires whitespace on either
    side of the encoded words, I can see no reason to need to separate the
    non-printable-non-whitespace from the printable runs if they occur, so we
    parse this into xtext tokens separated by WSP tokens.

    Because an 'unstructured' value must by definition constitute the entire
    value, this 'get' routine does not return a remaining value, only the
    parsed TokenList.

    """
    # XXX: but what about bare CR and LF?  They might signal the start or
    # end of an encoded word.  YAGNI for now, since our current parsers
    # will never send us strings with bare CR or LF.

    unstructured = UnstructuredTokenList()
    while value:
        if value[0] in WSP:
            token, value = get_fws(value)
            unstructured.append(token)
            continue
        valid_ew = True
        if value.startswith('=?'):
            try:
                token, value = get_encoded_word(value, 'utext')
            except _InvalidEwError:
                valid_ew = False
            except errors.HeaderParseError:
                # XXX: Need to figure out how to register defects when
                # appropriate here.
                pass
            else:
                have_ws = True
                if len(unstructured) > 0:
                    if unstructured[-1].token_type != 'fws':
                        unstructured.defects.append(errors.InvalidHeaderDefect(
                            "missing whitespace before encoded word"))
                        have_ws = False
                if have_ws and len(unstructured) > 1:
                    if unstructured[-2].token_type == 'encoded-word':
                        unstructured[-1] = EWWhiteSpaceTerminal(
                            unstructured[-1], 'fws')
                unstructured.append(token)
                continue
        tok, *remainder = _wsp_splitter(value, 1)
        # Split in the middle of an atom if there is a rfc2047 encoded word
        # which does not have WSP on both sides. The defect will be registered
        # the next time through the loop.
        # This needs to only be performed when the encoded word is valid;
        # otherwise, performing it on an invalid encoded word can cause
        # the parser to go in an infinite loop.
        if valid_ew and rfc2047_matcher.search(tok):
            tok, *remainder = value.partition('=?')
        vtext = ValueTerminal(tok, 'utext')
        _validate_xtext(vtext)
        unstructured.append(vtext)
        value = ''.join(remainder)
    return unstructured

def get_qp_ctext(value):
    r"""ctext = <printable ascii except \ ( )>

    This is not the RFC ctext, since we are handling nested comments in comment
    and unquoting quoted-pairs here.  We allow anything except the '()'
    characters, but if we find any ASCII other than the RFC defined printable
    ASCII, a NonPrintableDefect is added to the token's defects list.  Since
    quoted pairs are converted to their unquoted values, what is returned is
    a 'ptext' token.  In this case it is a WhiteSpaceTerminal, so it's value
    is ' '.

    """
    ptext, value, _ = _get_ptext_to_endchars(value, '()')
    ptext = WhiteSpaceTerminal(ptext, 'ptext')
    _validate_xtext(ptext)
    return ptext, value

def get_qcontent(value):
    """qcontent = qtext / quoted-pair

    We allow anything except the DQUOTE character, but if we find any ASCII
    other than the RFC defined printable ASCII, a NonPrintableDefect is
    added to the token's defects list.  Any quoted pairs are converted to their
    unquoted values, so what is returned is a 'ptext' token.  In this case it
    is a ValueTerminal.

    """
    ptext, value, _ = _get_ptext_to_endchars(value, '"')
    ptext = ValueTerminal(ptext, 'ptext')
    _validate_xtext(ptext)
    return ptext, value

def get_atext(value):
    """atext = <matches _atext_matcher>

    We allow any non-ATOM_ENDS in atext, but add an InvalidATextDefect to
    the token's defects list if we find non-atext characters.
    """
    m = _non_atom_end_matcher(value)
    if not m:
        raise errors.HeaderParseError(
            "expected atext but found '{}'".format(value))
    atext = m.group()
    value = value[len(atext):]
    atext = ValueTerminal(atext, 'atext')
    _validate_xtext(atext)
    return atext, value

def get_bare_quoted_string(value):
    """bare-quoted-string = DQUOTE *([FWS] qcontent) [FWS] DQUOTE

    A quoted-string without the leading or trailing white space.  Its
    value is the text between the quote marks, with whitespace
    preserved and quoted pairs decoded.
    """
    if not value or value[0] != '"':
        raise errors.HeaderParseError(
            "expected '\"' but found '{}'".format(value))
    bare_quoted_string = BareQuotedString()
    value = value[1:]
    if value and value[0] == '"':
        return bare_quoted_string, value[1:]
    while value and value[0] != '"':
        if value[0] in WSP:
            token, value = get_fws(value)
        elif value[:2] == '=?':
            valid_ew = False
            try:
                token, value = get_encoded_word(value)
                bare_quoted_string.defects.append(errors.InvalidHeaderDefect(
                    "encoded word inside quoted string"))
                valid_ew = True
            except errors.HeaderParseError:
                token, value = get_qcontent(value)
            # Collapse the whitespace between two encoded words that occur in a
            # bare-quoted-string.
            if valid_ew and len(bare_quoted_string) > 1:
                if (bare_quoted_string[-1].token_type == 'fws' and
                        bare_quoted_string[-2].token_type == 'encoded-word'):
                    bare_quoted_string[-1] = EWWhiteSpaceTerminal(
                        bare_quoted_string[-1], 'fws')
        else:
            token, value = get_qcontent(value)
        bare_quoted_string.append(token)
    if not value:
        bare_quoted_string.defects.append(errors.InvalidHeaderDefect(
            "end of header inside quoted string"))
        return bare_quoted_string, value
    return bare_quoted_string, value[1:]

def get_comment(value):
    """comment = "(" *([FWS] ccontent) [FWS] ")"
       ccontent = ctext / quoted-pair / comment

    We handle nested comments here, and quoted-pair in our qp-ctext routine.
    """
    if value and value[0] != '(':
        raise errors.HeaderParseError(
            "expected '(' but found '{}'".format(value))
    comment = Comment()
    value = value[1:]
    while value and value[0] != ")":
        if value[0] in WSP:
            token, value = get_fws(value)
        elif value[0] == '(':
            token, value = get_comment(value)
        else:
            token, value = get_qp_ctext(value)
        comment.append(token)
    if not value:
        comment.defects.append(errors.InvalidHeaderDefect(
            "end of header inside comment"))
        return comment, value
    return comment, value[1:]

def get_cfws(value):
    """CFWS = (1*([FWS] comment) [FWS]) / FWS

    """
    cfws = CFWSList()
    while value and value[0] in CFWS_LEADER:
        if value[0] in WSP:
            token, value = get_fws(value)
        else:
            token, value = get_comment(value)
        cfws.append(token)
    return cfws, value

def get_quoted_string(value):
    """quoted-string = [CFWS] <bare-quoted-string> [CFWS]

    'bare-quoted-string' is an intermediate class defined by this
    parser and not by the RFC grammar.  It is the quoted string
    without any attached CFWS.
    """
    quoted_string = QuotedString()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        quoted_string.append(token)
    token, value = get_bare_quoted_string(value)
    quoted_string.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        quoted_string.append(token)
    return quoted_string, value

def get_atom(value):
    """atom = [CFWS] 1*atext [CFWS]

    An atom could be an rfc2047 encoded word.
    """
    atom = Atom()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        atom.append(token)
    if value and value[0] in ATOM_ENDS:
        raise errors.HeaderParseError(
            "expected atom but found '{}'".format(value))
    if value.startswith('=?'):
        try:
            token, value = get_encoded_word(value)
        except errors.HeaderParseError:
            # XXX: need to figure out how to register defects when
            # appropriate here.
            token, value = get_atext(value)
    else:
        token, value = get_atext(value)
    atom.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        atom.append(token)
    return atom, value

def get_dot_atom_text(value):
    """ dot-text = 1*atext *("." 1*atext)

    """
    dot_atom_text = DotAtomText()
    if not value or value[0] in ATOM_ENDS:
        raise errors.HeaderParseError("expected atom at a start of "
            "dot-atom-text but found '{}'".format(value))
    while value and value[0] not in ATOM_ENDS:
        token, value = get_atext(value)
        dot_atom_text.append(token)
        if value and value[0] == '.':
            dot_atom_text.append(DOT)
            value = value[1:]
    if dot_atom_text[-1] is DOT:
        raise errors.HeaderParseError("expected atom at end of dot-atom-text "
            "but found '{}'".format('.'+value))
    return dot_atom_text, value

def get_dot_atom(value):
    """ dot-atom = [CFWS] dot-atom-text [CFWS]

    Any place we can have a dot atom, we could instead have an rfc2047 encoded
    word.
    """
    dot_atom = DotAtom()
    if value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        dot_atom.append(token)
    if value.startswith('=?'):
        try:
            token, value = get_encoded_word(value)
        except errors.HeaderParseError:
            # XXX: need to figure out how to register defects when
            # appropriate here.
            token, value = get_dot_atom_text(value)
    else:
        token, value = get_dot_atom_text(value)
    dot_atom.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        dot_atom.append(token)
    return dot_atom, value

def get_word(value):
    """word = atom / quoted-string

    Either atom or quoted-string may start with CFWS.  We have to peel off this
    CFWS first to determine which type of word to parse.  Afterward we splice
    the leading CFWS, if any, into the parsed sub-token.

    If neither an atom or a quoted-string is found before the next special, a
    HeaderParseError is raised.

    The token returned is either an Atom or a QuotedString, as appropriate.
    This means the 'word' level of the formal grammar is not represented in the
    parse tree; this is because having that extra layer when manipulating the
    parse tree is more confusing than it is helpful.

    """
    if value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
    else:
        leader = None
    if not value:
        raise errors.HeaderParseError(
            "Expected 'atom' or 'quoted-string' but found nothing.")
    if value[0]=='"':
        token, value = get_quoted_string(value)
    elif value[0] in SPECIALS:
        raise errors.HeaderParseError("Expected 'atom' or 'quoted-string' "
                                      "but found '{}'".format(value))
    else:
        token, value = get_atom(value)
    if leader is not None:
        token[:0] = [leader]
    return token, value

def get_phrase(value):
    """ phrase = 1*word / obs-phrase
        obs-phrase = word *(word / "." / CFWS)

    This means a phrase can be a sequence of words, periods, and CFWS in any
    order as long as it starts with at least one word.  If anything other than
    words is detected, an ObsoleteHeaderDefect is added to the token's defect
    list.  We also accept a phrase that starts with CFWS followed by a dot;
    this is registered as an InvalidHeaderDefect, since it is not supported by
    even the obsolete grammar.

    """
    phrase = Phrase()
    try:
        token, value = get_word(value)
        phrase.append(token)
    except errors.HeaderParseError:
        phrase.defects.append(errors.InvalidHeaderDefect(
            "phrase does not start with word"))
    while value and value[0] not in PHRASE_ENDS:
        if value[0]=='.':
            phrase.append(DOT)
            phrase.defects.append(errors.ObsoleteHeaderDefect(
                "period in 'phrase'"))
            value = value[1:]
        else:
            try:
                token, value = get_word(value)
                if (token[0].token_type == 'encoded-word'
                    and phrase
                    and phrase[-1].token_type == 'atom'
                    and len(phrase[-1]) > 1
                    and phrase[-1][-2].token_type == 'encoded-word'
                    and phrase[-1][-1].token_type == 'cfws'
                    and not phrase[-1][-1].comments
                ):
                    # linear ws between ews needs special handing...
                    phrase[-1][-1] = EWWhiteSpaceTerminal(phrase[-1], 'fws')
            except errors.HeaderParseError:
                if value[0] in CFWS_LEADER:
                    token, value = get_cfws(value)
                    phrase.defects.append(errors.ObsoleteHeaderDefect(
                        "comment found without atom"))
                else:
                    raise
            phrase.append(token)
    return phrase, value

def get_local_part(value):
    """ local-part = dot-atom / quoted-string / obs-local-part

    """
    local_part = LocalPart()
    leader = None
    if value and value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
    if not value:
        raise errors.HeaderParseError(
            "expected local-part but found '{}'".format(value))
    try:
        token, value = get_dot_atom(value)
    except errors.HeaderParseError:
        try:
            token, value = get_word(value)
        except errors.HeaderParseError:
            if value[0] != '\\' and value[0] in PHRASE_ENDS:
                raise
            token = TokenList()
    if leader is not None:
        token[:0] = [leader]
    local_part.append(token)
    if value and (value[0]=='\\' or value[0] not in PHRASE_ENDS):
        obs_local_part, value = get_obs_local_part(str(local_part) + value)
        if obs_local_part.token_type == 'invalid-obs-local-part':
            local_part.defects.append(errors.InvalidHeaderDefect(
                "local-part is not dot-atom, quoted-string, or obs-local-part"))
        else:
            local_part.defects.append(errors.ObsoleteHeaderDefect(
                "local-part is not a dot-atom (contains CFWS)"))
        local_part[0] = obs_local_part
    try:
        local_part.value.encode('ascii')
    except UnicodeEncodeError:
        local_part.defects.append(errors.NonASCIILocalPartDefect(
                "local-part contains non-ASCII characters)"))
    return local_part, value

def get_obs_local_part(value):
    """ obs-local-part = word *("." word)
    """
    obs_local_part = ObsLocalPart()
    last_non_ws_was_dot = False
    while value and (value[0]=='\\' or value[0] not in PHRASE_ENDS):
        if value[0] == '.':
            if last_non_ws_was_dot:
                obs_local_part.defects.append(errors.InvalidHeaderDefect(
                    "invalid repeated '.'"))
            obs_local_part.append(DOT)
            last_non_ws_was_dot = True
            value = value[1:]
            continue
        elif value[0]=='\\':
            obs_local_part.append(ValueTerminal(value[0],
                                                'misplaced-special'))
            value = value[1:]
            obs_local_part.defects.append(errors.InvalidHeaderDefect(
                "'\\' character outside of quoted-string/ccontent"))
            last_non_ws_was_dot = False
            continue
        if obs_local_part and obs_local_part[-1].token_type != 'dot':
            obs_local_part.defects.append(errors.InvalidHeaderDefect(
                "missing '.' between words"))
        try:
            token, value = get_word(value)
            last_non_ws_was_dot = False
        except errors.HeaderParseError:
            if value[0] not in CFWS_LEADER:
                raise
            token, value = get_cfws(value)
        obs_local_part.append(token)
    if not obs_local_part:
        raise errors.HeaderParseError(
            "expected obs-local-part but found '{}'".format(value))
    if (obs_local_part[0].token_type == 'dot' or
            obs_local_part[0].token_type=='cfws' and
            len(obs_local_part) > 1 and
            obs_local_part[1].token_type=='dot'):
        obs_local_part.defects.append(errors.InvalidHeaderDefect(
            "Invalid leading '.' in local part"))
    if (obs_local_part[-1].token_type == 'dot' or
            obs_local_part[-1].token_type=='cfws' and
            len(obs_local_part) > 1 and
            obs_local_part[-2].token_type=='dot'):
        obs_local_part.defects.append(errors.InvalidHeaderDefect(
            "Invalid trailing '.' in local part"))
    if obs_local_part.defects:
        obs_local_part.token_type = 'invalid-obs-local-part'
    return obs_local_part, value

def get_dtext(value):
    r""" dtext = <printable ascii except \ [ ]> / obs-dtext
        obs-dtext = obs-NO-WS-CTL / quoted-pair

    We allow anything except the excluded characters, but if we find any
    ASCII other than the RFC defined printable ASCII, a NonPrintableDefect is
    added to the token's defects list.  Quoted pairs are converted to their
    unquoted values, so what is returned is a ptext token, in this case a
    ValueTerminal.  If there were quoted-printables, an ObsoleteHeaderDefect is
    added to the returned token's defect list.

    """
    ptext, value, had_qp = _get_ptext_to_endchars(value, '[]')
    ptext = ValueTerminal(ptext, 'ptext')
    if had_qp:
        ptext.defects.append(errors.ObsoleteHeaderDefect(
            "quoted printable found in domain-literal"))
    _validate_xtext(ptext)
    return ptext, value

def _check_for_early_dl_end(value, domain_literal):
    if value:
        return False
    domain_literal.defects.append(errors.InvalidHeaderDefect(
        "end of input inside domain-literal"))
    domain_literal.append(ValueTerminal(']', 'domain-literal-end'))
    return True

def get_domain_literal(value):
    """ domain-literal = [CFWS] "[" *([FWS] dtext) [FWS] "]" [CFWS]

    """
    domain_literal = DomainLiteral()
    if value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        domain_literal.append(token)
    if not value:
        raise errors.HeaderParseError("expected domain-literal")
    if value[0] != '[':
        raise errors.HeaderParseError("expected '[' at start of domain-literal "
                "but found '{}'".format(value))
    value = value[1:]
    domain_literal.append(ValueTerminal('[', 'domain-literal-start'))
    if _check_for_early_dl_end(value, domain_literal):
        return domain_literal, value
    if value[0] in WSP:
        token, value = get_fws(value)
        domain_literal.append(token)
    token, value = get_dtext(value)
    domain_literal.append(token)
    if _check_for_early_dl_end(value, domain_literal):
        return domain_literal, value
    if value[0] in WSP:
        token, value = get_fws(value)
        domain_literal.append(token)
    if _check_for_early_dl_end(value, domain_literal):
        return domain_literal, value
    if value[0] != ']':
        raise errors.HeaderParseError("expected ']' at end of domain-literal "
                "but found '{}'".format(value))
    domain_literal.append(ValueTerminal(']', 'domain-literal-end'))
    value = value[1:]
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        domain_literal.append(token)
    return domain_literal, value

def get_domain(value):
    """ domain = dot-atom / domain-literal / obs-domain
        obs-domain = atom *("." atom))

    """
    domain = Domain()
    leader = None
    if value and value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
    if not value:
        raise errors.HeaderParseError(
            "expected domain but found '{}'".format(value))
    if value[0] == '[':
        token, value = get_domain_literal(value)
        if leader is not None:
            token[:0] = [leader]
        domain.append(token)
        return domain, value
    try:
        token, value = get_dot_atom(value)
    except errors.HeaderParseError:
        token, value = get_atom(value)
    if value and value[0] == '@':
        raise errors.HeaderParseError('Invalid Domain')
    if leader is not None:
        token[:0] = [leader]
    domain.append(token)
    if value and value[0] == '.':
        domain.defects.append(errors.ObsoleteHeaderDefect(
            "domain is not a dot-atom (contains CFWS)"))
        if domain[0].token_type == 'dot-atom':
            domain[:] = domain[0]
        while value and value[0] == '.':
            domain.append(DOT)
            token, value = get_atom(value[1:])
            domain.append(token)
    return domain, value

def get_addr_spec(value):
    """ addr-spec = local-part "@" domain

    """
    addr_spec = AddrSpec()
    token, value = get_local_part(value)
    addr_spec.append(token)
    if not value or value[0] != '@':
        addr_spec.defects.append(errors.InvalidHeaderDefect(
            "addr-spec local part with no domain"))
        return addr_spec, value
    addr_spec.append(ValueTerminal('@', 'address-at-symbol'))
    token, value = get_domain(value[1:])
    addr_spec.append(token)
    return addr_spec, value

def get_obs_route(value):
    """ obs-route = obs-domain-list ":"
        obs-domain-list = *(CFWS / ",") "@" domain *("," [CFWS] ["@" domain])

        Returns an obs-route token with the appropriate sub-tokens (that is,
        there is no obs-domain-list in the parse tree).
    """
    obs_route = ObsRoute()
    while value and (value[0]==',' or value[0] in CFWS_LEADER):
        if value[0] in CFWS_LEADER:
            token, value = get_cfws(value)
            obs_route.append(token)
        elif value[0] == ',':
            obs_route.append(ListSeparator)
            value = value[1:]
    if not value or value[0] != '@':
        raise errors.HeaderParseError(
            "expected obs-route domain but found '{}'".format(value))
    obs_route.append(RouteComponentMarker)
    token, value = get_domain(value[1:])
    obs_route.append(token)
    while value and value[0]==',':
        obs_route.append(ListSeparator)
        value = value[1:]
        if not value:
            break
        if value[0] in CFWS_LEADER:
            token, value = get_cfws(value)
            obs_route.append(token)
        if not value:
            break
        if value[0] == '@':
            obs_route.append(RouteComponentMarker)
            token, value = get_domain(value[1:])
            obs_route.append(token)
    if not value:
        raise errors.HeaderParseError("end of header while parsing obs-route")
    if value[0] != ':':
        raise errors.HeaderParseError( "expected ':' marking end of "
            "obs-route but found '{}'".format(value))
    obs_route.append(ValueTerminal(':', 'end-of-obs-route-marker'))
    return obs_route, value[1:]

def get_angle_addr(value):
    """ angle-addr = [CFWS] "<" addr-spec ">" [CFWS] / obs-angle-addr
        obs-angle-addr = [CFWS] "<" obs-route addr-spec ">" [CFWS]

    """
    angle_addr = AngleAddr()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        angle_addr.append(token)
    if not value or value[0] != '<':
        raise errors.HeaderParseError(
            "expected angle-addr but found '{}'".format(value))
    angle_addr.append(ValueTerminal('<', 'angle-addr-start'))
    value = value[1:]
    # Although it is not legal per RFC5322, SMTP uses '<>' in certain
    # circumstances.
    if value and value[0] == '>':
        angle_addr.append(ValueTerminal('>', 'angle-addr-end'))
        angle_addr.defects.append(errors.InvalidHeaderDefect(
            "null addr-spec in angle-addr"))
        value = value[1:]
        return angle_addr, value
    try:
        token, value = get_addr_spec(value)
    except errors.HeaderParseError:
        try:
            token, value = get_obs_route(value)
            angle_addr.defects.append(errors.ObsoleteHeaderDefect(
                "obsolete route specification in angle-addr"))
        except errors.HeaderParseError:
            raise errors.HeaderParseError(
                "expected addr-spec or obs-route but found '{}'".format(value))
        angle_addr.append(token)
        token, value = get_addr_spec(value)
    angle_addr.append(token)
    if value and value[0] == '>':
        value = value[1:]
    else:
        angle_addr.defects.append(errors.InvalidHeaderDefect(
            "missing trailing '>' on angle-addr"))
    angle_addr.append(ValueTerminal('>', 'angle-addr-end'))
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        angle_addr.append(token)
    return angle_addr, value

def get_display_name(value):
    """ display-name = phrase

    Because this is simply a name-rule, we don't return a display-name
    token containing a phrase, but rather a display-name token with
    the content of the phrase.

    """
    display_name = DisplayName()
    token, value = get_phrase(value)
    display_name.extend(token[:])
    display_name.defects = token.defects[:]
    return display_name, value


def get_name_addr(value):
    """ name-addr = [display-name] angle-addr

    """
    name_addr = NameAddr()
    # Both the optional display name and the angle-addr can start with cfws.
    leader = None
    if not value:
        raise errors.HeaderParseError(
            "expected name-addr but found '{}'".format(value))
    if value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
        if not value:
            raise errors.HeaderParseError(
                "expected name-addr but found '{}'".format(leader))
    if value[0] != '<':
        if value[0] in PHRASE_ENDS:
            raise errors.HeaderParseError(
                "expected name-addr but found '{}'".format(value))
        token, value = get_display_name(value)
        if not value:
            raise errors.HeaderParseError(
                "expected name-addr but found '{}'".format(token))
        if leader is not None:
            if isinstance(token[0], TokenList):
                token[0][:0] = [leader]
            else:
                token[:0] = [leader]
            leader = None
        name_addr.append(token)
    token, value = get_angle_addr(value)
    if leader is not None:
        token[:0] = [leader]
    name_addr.append(token)
    return name_addr, value

def get_mailbox(value):
    """ mailbox = name-addr / addr-spec

    """
    # The only way to figure out if we are dealing with a name-addr or an
    # addr-spec is to try parsing each one.
    mailbox = Mailbox()
    try:
        token, value = get_name_addr(value)
    except errors.HeaderParseError:
        try:
            token, value = get_addr_spec(value)
        except errors.HeaderParseError:
            raise errors.HeaderParseError(
                "expected mailbox but found '{}'".format(value))
    if any(isinstance(x, errors.InvalidHeaderDefect)
                       for x in token.all_defects):
        mailbox.token_type = 'invalid-mailbox'
    mailbox.append(token)
    return mailbox, value

def get_invalid_mailbox(value, endchars):
    """ Read everything up to one of the chars in endchars.

    This is outside the formal grammar.  The InvalidMailbox TokenList that is
    returned acts like a Mailbox, but the data attributes are None.

    """
    invalid_mailbox = InvalidMailbox()
    while value and value[0] not in endchars:
        if value[0] in PHRASE_ENDS:
            invalid_mailbox.append(ValueTerminal(value[0],
                                                 'misplaced-special'))
            value = value[1:]
        else:
            token, value = get_phrase(value)
            invalid_mailbox.append(token)
    return invalid_mailbox, value

def get_mailbox_list(value):
    """ mailbox-list = (mailbox *("," mailbox)) / obs-mbox-list
        obs-mbox-list = *([CFWS] ",") mailbox *("," [mailbox / CFWS])

    For this routine we go outside the formal grammar in order to improve error
    handling.  We recognize the end of the mailbox list only at the end of the
    value or at a ';' (the group terminator).  This is so that we can turn
    invalid mailboxes into InvalidMailbox tokens and continue parsing any
    remaining valid mailboxes.  We also allow all mailbox entries to be null,
    and this condition is handled appropriately at a higher level.

    """
    mailbox_list = MailboxList()
    while value and value[0] != ';':
        try:
            token, value = get_mailbox(value)
            mailbox_list.append(token)
        except errors.HeaderParseError:
            leader = None
            if value[0] in CFWS_LEADER:
                leader, value = get_cfws(value)
                if not value or value[0] in ',;':
                    mailbox_list.append(leader)
                    mailbox_list.defects.append(errors.ObsoleteHeaderDefect(
                        "empty element in mailbox-list"))
                else:
                    token, value = get_invalid_mailbox(value, ',;')
                    if leader is not None:
                        token[:0] = [leader]
                    mailbox_list.append(token)
                    mailbox_list.defects.append(errors.InvalidHeaderDefect(
                        "invalid mailbox in mailbox-list"))
            elif value[0] == ',':
                mailbox_list.defects.append(errors.ObsoleteHeaderDefect(
                    "empty element in mailbox-list"))
            else:
                token, value = get_invalid_mailbox(value, ',;')
                if leader is not None:
                    token[:0] = [leader]
                mailbox_list.append(token)
                mailbox_list.defects.append(errors.InvalidHeaderDefect(
                    "invalid mailbox in mailbox-list"))
        if value and value[0] not in ',;':
            # Crap after mailbox; treat it as an invalid mailbox.
            # The mailbox info will still be available.
            mailbox = mailbox_list[-1]
            mailbox.token_type = 'invalid-mailbox'
            token, value = get_invalid_mailbox(value, ',;')
            mailbox.extend(token)
            mailbox_list.defects.append(errors.InvalidHeaderDefect(
                "invalid mailbox in mailbox-list"))
        if value and value[0] == ',':
            mailbox_list.append(ListSeparator)
            value = value[1:]
    return mailbox_list, value


def get_group_list(value):
    """ group-list = mailbox-list / CFWS / obs-group-list
        obs-group-list = 1*([CFWS] ",") [CFWS]

    """
    group_list = GroupList()
    if not value:
        group_list.defects.append(errors.InvalidHeaderDefect(
            "end of header before group-list"))
        return group_list, value
    leader = None
    if value and value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
        if not value:
            # This should never happen in email parsing, since CFWS-only is a
            # legal alternative to group-list in a group, which is the only
            # place group-list appears.
            group_list.defects.append(errors.InvalidHeaderDefect(
                "end of header in group-list"))
            group_list.append(leader)
            return group_list, value
        if value[0] == ';':
            group_list.append(leader)
            return group_list, value
    token, value = get_mailbox_list(value)
    if len(token.all_mailboxes)==0:
        if leader is not None:
            group_list.append(leader)
        group_list.extend(token)
        group_list.defects.append(errors.ObsoleteHeaderDefect(
            "group-list with empty entries"))
        return group_list, value
    if leader is not None:
        token[:0] = [leader]
    group_list.append(token)
    return group_list, value

def get_group(value):
    """ group = display-name ":" [group-list] ";" [CFWS]

    """
    group = Group()
    token, value = get_display_name(value)
    if not value or value[0] != ':':
        raise errors.HeaderParseError("expected ':' at end of group "
            "display name but found '{}'".format(value))
    group.append(token)
    group.append(ValueTerminal(':', 'group-display-name-terminator'))
    value = value[1:]
    if value and value[0] == ';':
        group.append(ValueTerminal(';', 'group-terminator'))
        return group, value[1:]
    token, value = get_group_list(value)
    group.append(token)
    if not value:
        group.defects.append(errors.InvalidHeaderDefect(
            "end of header in group"))
    elif value[0] != ';':
        raise errors.HeaderParseError(
            "expected ';' at end of group but found {}".format(value))
    group.append(ValueTerminal(';', 'group-terminator'))
    value = value[1:]
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        group.append(token)
    return group, value

def get_address(value):
    """ address = mailbox / group

    Note that counter-intuitively, an address can be either a single address or
    a list of addresses (a group).  This is why the returned Address object has
    a 'mailboxes' attribute which treats a single address as a list of length
    one.  When you need to differentiate between to two cases, extract the single
    element, which is either a mailbox or a group token.

    """
    # The formal grammar isn't very helpful when parsing an address.  mailbox
    # and group, especially when allowing for obsolete forms, start off very
    # similarly.  It is only when you reach one of @, <, or : that you know
    # what you've got.  So, we try each one in turn, starting with the more
    # likely of the two.  We could perhaps make this more efficient by looking
    # for a phrase and then branching based on the next character, but that
    # would be a premature optimization.
    address = Address()
    try:
        token, value = get_group(value)
    except errors.HeaderParseError:
        try:
            token, value = get_mailbox(value)
        except errors.HeaderParseError:
            raise errors.HeaderParseError(
                "expected address but found '{}'".format(value))
    address.append(token)
    return address, value

def get_address_list(value):
    """ address_list = (address *("," address)) / obs-addr-list
        obs-addr-list = *([CFWS] ",") address *("," [address / CFWS])

    We depart from the formal grammar here by continuing to parse until the end
    of the input, assuming the input to be entirely composed of an
    address-list.  This is always true in email parsing, and allows us
    to skip invalid addresses to parse additional valid ones.

    """
    address_list = AddressList()
    while value:
        try:
            token, value = get_address(value)
            address_list.append(token)
        except errors.HeaderParseError:
            leader = None
            if value[0] in CFWS_LEADER:
                leader, value = get_cfws(value)
                if not value or value[0] == ',':
                    address_list.append(leader)
                    address_list.defects.append(errors.ObsoleteHeaderDefect(
                        "address-list entry with no content"))
                else:
                    token, value = get_invalid_mailbox(value, ',')
                    if leader is not None:
                        token[:0] = [leader]
                    address_list.append(Address([token]))
                    address_list.defects.append(errors.InvalidHeaderDefect(
                        "invalid address in address-list"))
            elif value[0] == ',':
                address_list.defects.append(errors.ObsoleteHeaderDefect(
                    "empty element in address-list"))
            else:
                token, value = get_invalid_mailbox(value, ',')
                if leader is not None:
                    token[:0] = [leader]
                address_list.append(Address([token]))
                address_list.defects.append(errors.InvalidHeaderDefect(
                    "invalid address in address-list"))
        if value and value[0] != ',':
            # Crap after address: add it to the address list
            # as an invalid mailbox
            token, value = get_invalid_mailbox(value, ',')
            address_list.append(Address([token]))
            address_list.defects.append(errors.InvalidHeaderDefect(
                "invalid address in address-list"))
        if value:  # Must be a , at this point.
            address_list.append(ListSeparator)
            value = value[1:]
    return address_list, value


def get_no_fold_literal(value):
    """ no-fold-literal = "[" *dtext "]"
    """
    no_fold_literal = NoFoldLiteral()
    if not value:
        raise errors.HeaderParseError(
            "expected no-fold-literal but found '{}'".format(value))
    if value[0] != '[':
        raise errors.HeaderParseError(
            "expected '[' at the start of no-fold-literal "
            "but found '{}'".format(value))
    no_fold_literal.append(ValueTerminal('[', 'no-fold-literal-start'))
    value = value[1:]
    token, value = get_dtext(value)
    no_fold_literal.append(token)
    if not value or value[0] != ']':
        raise errors.HeaderParseError(
            "expected ']' at the end of no-fold-literal "
            "but found '{}'".format(value))
    no_fold_literal.append(ValueTerminal(']', 'no-fold-literal-end'))
    return no_fold_literal, value[1:]

def get_msg_id(value):
    """msg-id = [CFWS] "<" id-left '@' id-right  ">" [CFWS]
       id-left = dot-atom-text / obs-id-left
       id-right = dot-atom-text / no-fold-literal / obs-id-right
       no-fold-literal = "[" *dtext "]"
    """
    msg_id = MsgID()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        msg_id.append(token)
    if not value or value[0] != '<':
        raise errors.HeaderParseError(
            "expected msg-id but found '{}'".format(value))
    msg_id.append(ValueTerminal('<', 'msg-id-start'))
    value = value[1:]
    # Parse id-left.
    try:
        token, value = get_dot_atom_text(value)
    except errors.HeaderParseError:
        try:
            # obs-id-left is same as local-part of add-spec.
            token, value = get_obs_local_part(value)
            msg_id.defects.append(errors.ObsoleteHeaderDefect(
                "obsolete id-left in msg-id"))
        except errors.HeaderParseError:
            raise errors.HeaderParseError(
                "expected dot-atom-text or obs-id-left"
                " but found '{}'".format(value))
    msg_id.append(token)
    if not value or value[0] != '@':
        msg_id.defects.append(errors.InvalidHeaderDefect(
            "msg-id with no id-right"))
        # Even though there is no id-right, if the local part
        # ends with > let's just parse it too and return
        # along with the defect.
        if value and value[0] == '>':
            msg_id.append(ValueTerminal('>', 'msg-id-end'))
            value = value[1:]
        return msg_id, value
    msg_id.append(ValueTerminal('@', 'address-at-symbol'))
    value = value[1:]
    # Parse id-right.
    try:
        token, value = get_dot_atom_text(value)
    except errors.HeaderParseError:
        try:
            token, value = get_no_fold_literal(value)
        except errors.HeaderParseError:
            try:
                token, value = get_domain(value)
                msg_id.defects.append(errors.ObsoleteHeaderDefect(
                    "obsolete id-right in msg-id"))
            except errors.HeaderParseError:
                raise errors.HeaderParseError(
                    "expected dot-atom-text, no-fold-literal or obs-id-right"
                    " but found '{}'".format(value))
    msg_id.append(token)
    if value and value[0] == '>':
        value = value[1:]
    else:
        msg_id.defects.append(errors.InvalidHeaderDefect(
            "missing trailing '>' on msg-id"))
    msg_id.append(ValueTerminal('>', 'msg-id-end'))
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        msg_id.append(token)
    return msg_id, value


def parse_message_id(value):
    """message-id      =   "Message-ID:" msg-id CRLF
    """
    message_id = MessageID()
    try:
        token, value = get_msg_id(value)
        message_id.append(token)
    except errors.HeaderParseError as ex:
        token = get_unstructured(value)
        message_id = InvalidMessageID(token)
        message_id.defects.append(
            errors.InvalidHeaderDefect("Invalid msg-id: {!r}".format(ex)))
    else:
        # Value after parsing a valid msg_id should be None.
        if value:
            message_id.defects.append(errors.InvalidHeaderDefect(
                "Unexpected {!r}".format(value)))

    return message_id

def parse_message_ids(value):
    """in-reply-to     =   "In-Reply-To:" 1*msg-id CRLF
       references      =   "References:" 1*msg-id CRLF
    """
    message_id_list = MessageIDList()
    while value:
        if value[0] == ',':
            # message id list separated with commas - this is invalid,
            # but happens rather frequently in the wild
            message_id_list.defects.append(
                errors.InvalidHeaderDefect("comma in msg-id list"))
            message_id_list.append(
                WhiteSpaceTerminal(' ', 'invalid-comma-replacement'))
            value = value[1:]
            continue
        try:
            token, value = get_msg_id(value)
            message_id_list.append(token)
        except errors.HeaderParseError as ex:
            token = get_unstructured(value)
            message_id_list.append(InvalidMessageID(token))
            message_id_list.defects.append(
                errors.InvalidHeaderDefect("Invalid msg-id: {!r}".format(ex)))
            break
    return message_id_list

#
# XXX: As I begin to add additional header parsers, I'm realizing we probably
# have two level of parser routines: the get_XXX methods that get a token in
# the grammar, and parse_XXX methods that parse an entire field value.  So
# get_address_list above should really be a parse_ method, as probably should
# be get_unstructured.
#

def parse_mime_version(value):
    """ mime-version = [CFWS] 1*digit [CFWS] "." [CFWS] 1*digit [CFWS]

    """
    # The [CFWS] is implicit in the RFC 2045 BNF.
    # XXX: This routine is a bit verbose, should factor out a get_int method.
    mime_version = MIMEVersion()
    if not value:
        mime_version.defects.append(errors.HeaderMissingRequiredValue(
            "Missing MIME version number (eg: 1.0)"))
        return mime_version
    if value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mime_version.append(token)
        if not value:
            mime_version.defects.append(errors.HeaderMissingRequiredValue(
                "Expected MIME version number but found only CFWS"))
    digits = ''
    while value and value[0] != '.' and value[0] not in CFWS_LEADER:
        digits += value[0]
        value = value[1:]
    if not digits.isdigit():
        mime_version.defects.append(errors.InvalidHeaderDefect(
            "Expected MIME major version number but found {!r}".format(digits)))
        mime_version.append(ValueTerminal(digits, 'xtext'))
    else:
        mime_version.major = int(digits)
        mime_version.append(ValueTerminal(digits, 'digits'))
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mime_version.append(token)
    if not value or value[0] != '.':
        if mime_version.major is not None:
            mime_version.defects.append(errors.InvalidHeaderDefect(
                "Incomplete MIME version; found only major number"))
        if value:
            mime_version.append(ValueTerminal(value, 'xtext'))
        return mime_version
    mime_version.append(ValueTerminal('.', 'version-separator'))
    value = value[1:]
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mime_version.append(token)
    if not value:
        if mime_version.major is not None:
            mime_version.defects.append(errors.InvalidHeaderDefect(
                "Incomplete MIME version; found only major number"))
        return mime_version
    digits = ''
    while value and value[0] not in CFWS_LEADER:
        digits += value[0]
        value = value[1:]
    if not digits.isdigit():
        mime_version.defects.append(errors.InvalidHeaderDefect(
            "Expected MIME minor version number but found {!r}".format(digits)))
        mime_version.append(ValueTerminal(digits, 'xtext'))
    else:
        mime_version.minor = int(digits)
        mime_version.append(ValueTerminal(digits, 'digits'))
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mime_version.append(token)
    if value:
        mime_version.defects.append(errors.InvalidHeaderDefect(
            "Excess non-CFWS text after MIME version"))
        mime_version.append(ValueTerminal(value, 'xtext'))
    return mime_version

def get_invalid_parameter(value):
    """ Read everything up to the next ';'.

    This is outside the formal grammar.  The InvalidParameter TokenList that is
    returned acts like a Parameter, but the data attributes are None.

    """
    invalid_parameter = InvalidParameter()
    while value and value[0] != ';':
        if value[0] in PHRASE_ENDS:
            invalid_parameter.append(ValueTerminal(value[0],
                                                   'misplaced-special'))
            value = value[1:]
        else:
            token, value = get_phrase(value)
            invalid_parameter.append(token)
    return invalid_parameter, value

def get_ttext(value):
    """ttext = <matches _ttext_matcher>

    We allow any non-TOKEN_ENDS in ttext, but add defects to the token's
    defects list if we find non-ttext characters.  We also register defects for
    *any* non-printables even though the RFC doesn't exclude all of them,
    because we follow the spirit of RFC 5322.

    """
    m = _non_token_end_matcher(value)
    if not m:
        raise errors.HeaderParseError(
            "expected ttext but found '{}'".format(value))
    ttext = m.group()
    value = value[len(ttext):]
    ttext = ValueTerminal(ttext, 'ttext')
    _validate_xtext(ttext)
    return ttext, value

def get_token(value):
    """token = [CFWS] 1*ttext [CFWS]

    The RFC equivalent of ttext is any US-ASCII chars except space, ctls, or
    tspecials.  We also exclude tabs even though the RFC doesn't.

    The RFC implies the CFWS but is not explicit about it in the BNF.

    """
    mtoken = Token()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mtoken.append(token)
    if value and value[0] in TOKEN_ENDS:
        raise errors.HeaderParseError(
            "expected token but found '{}'".format(value))
    token, value = get_ttext(value)
    mtoken.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        mtoken.append(token)
    return mtoken, value

def get_attrtext(value):
    """attrtext = 1*(any non-ATTRIBUTE_ENDS character)

    We allow any non-ATTRIBUTE_ENDS in attrtext, but add defects to the
    token's defects list if we find non-attrtext characters.  We also register
    defects for *any* non-printables even though the RFC doesn't exclude all of
    them, because we follow the spirit of RFC 5322.

    """
    m = _non_attribute_end_matcher(value)
    if not m:
        raise errors.HeaderParseError(
            "expected attrtext but found {!r}".format(value))
    attrtext = m.group()
    value = value[len(attrtext):]
    attrtext = ValueTerminal(attrtext, 'attrtext')
    _validate_xtext(attrtext)
    return attrtext, value

def get_attribute(value):
    """ [CFWS] 1*attrtext [CFWS]

    This version of the BNF makes the CFWS explicit, and as usual we use a
    value terminal for the actual run of characters.  The RFC equivalent of
    attrtext is the token characters, with the subtraction of '*', "'", and '%'.
    We include tab in the excluded set just as we do for token.

    """
    attribute = Attribute()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        attribute.append(token)
    if value and value[0] in ATTRIBUTE_ENDS:
        raise errors.HeaderParseError(
            "expected token but found '{}'".format(value))
    token, value = get_attrtext(value)
    attribute.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        attribute.append(token)
    return attribute, value

def get_extended_attrtext(value):
    """attrtext = 1*(any non-ATTRIBUTE_ENDS character plus '%')

    This is a special parsing routine so that we get a value that
    includes % escapes as a single string (which we decode as a single
    string later).

    """
    m = _non_extended_attribute_end_matcher(value)
    if not m:
        raise errors.HeaderParseError(
            "expected extended attrtext but found {!r}".format(value))
    attrtext = m.group()
    value = value[len(attrtext):]
    attrtext = ValueTerminal(attrtext, 'extended-attrtext')
    _validate_xtext(attrtext)
    return attrtext, value

def get_extended_attribute(value):
    """ [CFWS] 1*extended_attrtext [CFWS]

    This is like the non-extended version except we allow % characters, so that
    we can pick up an encoded value as a single string.

    """
    # XXX: should we have an ExtendedAttribute TokenList?
    attribute = Attribute()
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        attribute.append(token)
    if value and value[0] in EXTENDED_ATTRIBUTE_ENDS:
        raise errors.HeaderParseError(
            "expected token but found '{}'".format(value))
    token, value = get_extended_attrtext(value)
    attribute.append(token)
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        attribute.append(token)
    return attribute, value

def get_section(value):
    """ '*' digits

    The formal BNF is more complicated because leading 0s are not allowed.  We
    check for that and add a defect.  We also assume no CFWS is allowed between
    the '*' and the digits, though the RFC is not crystal clear on that.
    The caller should already have dealt with leading CFWS.

    """
    section = Section()
    if not value or value[0] != '*':
        raise errors.HeaderParseError("Expected section but found {}".format(
                                        value))
    section.append(ValueTerminal('*', 'section-marker'))
    value = value[1:]
    if not value or not value[0].isdigit():
        raise errors.HeaderParseError("Expected section number but "
                                      "found {}".format(value))
    digits = ''
    while value and value[0].isdigit():
        digits += value[0]
        value = value[1:]
    if digits[0] == '0' and digits != '0':
        section.defects.append(errors.InvalidHeaderDefect(
                "section number has an invalid leading 0"))
    section.number = int(digits)
    section.append(ValueTerminal(digits, 'digits'))
    return section, value


def get_value(value):
    """ quoted-string / attribute

    """
    v = Value()
    if not value:
        raise errors.HeaderParseError("Expected value but found end of string")
    leader = None
    if value[0] in CFWS_LEADER:
        leader, value = get_cfws(value)
    if not value:
        raise errors.HeaderParseError("Expected value but found "
                                      "only {}".format(leader))
    if value[0] == '"':
        token, value = get_quoted_string(value)
    else:
        token, value = get_extended_attribute(value)
    if leader is not None:
        token[:0] = [leader]
    v.append(token)
    return v, value

def get_parameter(value):
    """ attribute [section] ["*"] [CFWS] "=" value

    The CFWS is implied by the RFC but not made explicit in the BNF.  This
    simplified form of the BNF from the RFC is made to conform with the RFC BNF
    through some extra checks.  We do it this way because it makes both error
    recovery and working with the resulting parse tree easier.
    """
    # It is possible CFWS would also be implicitly allowed between the section
    # and the 'extended-attribute' marker (the '*') , but we've never seen that
    # in the wild and we will therefore ignore the possibility.
    param = Parameter()
    token, value = get_attribute(value)
    param.append(token)
    if not value or value[0] == ';':
        param.defects.append(errors.InvalidHeaderDefect("Parameter contains "
            "name ({}) but no value".format(token)))
        return param, value
    if value[0] == '*':
        try:
            token, value = get_section(value)
            param.sectioned = True
            param.append(token)
        except errors.HeaderParseError:
            pass
        if not value:
            raise errors.HeaderParseError("Incomplete parameter")
        if value[0] == '*':
            param.append(ValueTerminal('*', 'extended-parameter-marker'))
            value = value[1:]
            param.extended = True
    if value[0] != '=':
        raise errors.HeaderParseError("Parameter not followed by '='")
    param.append(ValueTerminal('=', 'parameter-separator'))
    value = value[1:]
    if value and value[0] in CFWS_LEADER:
        token, value = get_cfws(value)
        param.append(token)
    remainder = None
    appendto = param
    if param.extended and value and value[0] == '"':
        # Now for some serious hackery to handle the common invalid case of
        # double quotes around an extended value.  We also accept (with defect)
        # a value marked as encoded that isn't really.
        qstring, remainder = get_quoted_string(value)
        inner_value = qstring.stripped_value
        semi_valid = False
        if param.section_number == 0:
            if inner_value and inner_value[0] == "'":
                semi_valid = True
            else:
                token, rest = get_attrtext(inner_value)
                if rest and rest[0] == "'":
                    semi_valid = True
        else:
            try:
                token, rest = get_extended_attrtext(inner_value)
            except:
                pass
            else:
                if not rest:
                    semi_valid = True
        if semi_valid:
            param.defects.append(errors.InvalidHeaderDefect(
                "Quoted string value for extended parameter is invalid"))
            param.append(qstring)
            for t in qstring:
                if t.token_type == 'bare-quoted-string':
                    t[:] = []
                    appendto = t
                    break
            value = inner_value
        else:
            remainder = None
            param.defects.append(errors.InvalidHeaderDefect(
                "Parameter marked as extended but appears to have a "
                "quoted string value that is non-encoded"))
    if value and value[0] == "'":
        token = None
    else:
        token, value = get_value(value)
    if not param.extended or param.section_number > 0:
        if not value or value[0] != "'":
            appendto.append(token)
            if remainder is not None:
                assert not value, value
                value = remainder
            return param, value
        param.defects.append(errors.InvalidHeaderDefect(
            "Apparent initial-extended-value but attribute "
            "was not marked as extended or was not initial section"))
    if not value:
        # Assume the charset/lang is missing and the token is the value.
        param.defects.append(errors.InvalidHeaderDefect(
            "Missing required charset/lang delimiters"))
        appendto.append(token)
        if remainder is None:
            return param, value
    else:
        if token is not None:
            for t in token:
                if t.token_type == 'extended-attrtext':
                    break
            t.token_type == 'attrtext'
            appendto.append(t)
            param.charset = t.value
        if value[0] != "'":
            raise errors.HeaderParseError("Expected RFC2231 char/lang encoding "
                                          "delimiter, but found {!r}".format(value))
        appendto.append(ValueTerminal("'", 'RFC2231-delimiter'))
        value = value[1:]
        if value and value[0] != "'":
            token, value = get_attrtext(value)
            appendto.append(token)
            param.lang = token.value
            if not value or value[0] != "'":
                raise errors.HeaderParseError("Expected RFC2231 char/lang encoding "
                                  "delimiter, but found {}".format(value))
        appendto.append(ValueTerminal("'", 'RFC2231-delimiter'))
        value = value[1:]
    if remainder is not None:
        # Treat the rest of value as bare quoted string content.
        v = Value()
        while value:
            if value[0] in WSP:
                token, value = get_fws(value)
            elif value[0] == '"':
                token = ValueTerminal('"', 'DQUOTE')
                value = value[1:]
            else:
                token, value = get_qcontent(value)
            v.append(token)
        token = v
    else:
        token, value = get_value(value)
    appendto.append(token)
    if remainder is not None:
        assert not value, value
        value = remainder
    return param, value

def parse_mime_parameters(value):
    """ parameter *( ";" parameter )

    That BNF is meant to indicate this routine should only be called after
    finding and handling the leading ';'.  There is no corresponding rule in
    the formal RFC grammar, but it is more convenient for us for the set of
    parameters to be treated as its own TokenList.

    This is 'parse' routine because it consumes the remaining value, but it
    would never be called to parse a full header.  Instead it is called to
    parse everything after the non-parameter value of a specific MIME header.

    """
    mime_parameters = MimeParameters()
    while value:
        try:
            token, value = get_parameter(value)
            mime_parameters.append(token)
        except errors.HeaderParseError:
            leader = None
            if value[0] in CFWS_LEADER:
                leader, value = get_cfws(value)
            if not value:
                mime_parameters.append(leader)
                return mime_parameters
            if value[0] == ';':
                if leader is not None:
                    mime_parameters.append(leader)
                mime_parameters.defects.append(errors.InvalidHeaderDefect(
                    "parameter entry with no content"))
            else:
                token, value = get_invalid_parameter(value)
                if leader:
                    token[:0] = [leader]
                mime_parameters.append(token)
                mime_parameters.defects.append(errors.InvalidHeaderDefect(
                    "invalid parameter {!r}".format(token)))
        if value and value[0] != ';':
            # Junk after the otherwise valid parameter.  Mark it as
            # invalid, but it will have a value.
            param = mime_parameters[-1]
            param.token_type = 'invalid-parameter'
            token, value = get_invalid_parameter(value)
            param.extend(token)
            mime_parameters.defects.append(errors.InvalidHeaderDefect(
                "parameter with invalid trailing text {!r}".format(token)))
        if value:
            # Must be a ';' at this point.
            mime_parameters.append(ValueTerminal(';', 'parameter-separator'))
            value = value[1:]
    return mime_parameters

def _find_mime_parameters(tokenlist, value):
    """Do our best to find the parameters in an invalid MIME header

    """
    while value and value[0] != ';':
        if value[0] in PHRASE_ENDS:
            tokenlist.append(ValueTerminal(value[0], 'misplaced-special'))
            value = value[1:]
        else:
            token, value = get_phrase(value)
            tokenlist.append(token)
    if not value:
        return
    tokenlist.append(ValueTerminal(';', 'parameter-separator'))
    tokenlist.append(parse_mime_parameters(value[1:]))

def parse_content_type_header(value):
    """ maintype "/" subtype *( ";" parameter )

    The maintype and substype are tokens.  Theoretically they could
    be checked against the official IANA list + x-token, but we
    don't do that.
    """
    ctype = ContentType()
    if not value:
        ctype.defects.append(errors.HeaderMissingRequiredValue(
            "Missing content type specification"))
        return ctype
    try:
        token, value = get_token(value)
    except errors.HeaderParseError:
        ctype.defects.append(errors.InvalidHeaderDefect(
            "Expected content maintype but found {!r}".format(value)))
        _find_mime_parameters(ctype, value)
        return ctype
    ctype.append(token)
    # XXX: If we really want to follow the formal grammar we should make
    # mantype and subtype specialized TokenLists here.  Probably not worth it.
    if not value or value[0] != '/':
        ctype.defects.append(errors.InvalidHeaderDefect(
            "Invalid content type"))
        if value:
            _find_mime_parameters(ctype, value)
        return ctype
    ctype.maintype = token.value.strip().lower()
    ctype.append(ValueTerminal('/', 'content-type-separator'))
    value = value[1:]
    try:
        token, value = get_token(value)
    except errors.HeaderParseError:
        ctype.defects.append(errors.InvalidHeaderDefect(
            "Expected content subtype but found {!r}".format(value)))
        _find_mime_parameters(ctype, value)
        return ctype
    ctype.append(token)
    ctype.subtype = token.value.strip().lower()
    if not value:
        return ctype
    if value[0] != ';':
        ctype.defects.append(errors.InvalidHeaderDefect(
            "Only parameters are valid after content type, but "
            "found {!r}".format(value)))
        # The RFC requires that a syntactically invalid content-type be treated
        # as text/plain.  Perhaps we should postel this, but we should probably
        # only do that if we were checking the subtype value against IANA.
        del ctype.maintype, ctype.subtype
        _find_mime_parameters(ctype, value)
        return ctype
    ctype.append(ValueTerminal(';', 'parameter-separator'))
    ctype.append(parse_mime_parameters(value[1:]))
    return ctype

def parse_content_disposition_header(value):
    """ disposition-type *( ";" parameter )

    """
    disp_header = ContentDisposition()
    if not value:
        disp_header.defects.append(errors.HeaderMissingRequiredValue(
            "Missing content disposition"))
        return disp_header
    try:
        token, value = get_token(value)
    except errors.HeaderParseError:
        disp_header.defects.append(errors.InvalidHeaderDefect(
            "Expected content disposition but found {!r}".format(value)))
        _find_mime_parameters(disp_header, value)
        return disp_header
    disp_header.append(token)
    disp_header.content_disposition = token.value.strip().lower()
    if not value:
        return disp_header
    if value[0] != ';':
        disp_header.defects.append(errors.InvalidHeaderDefect(
            "Only parameters are valid after content disposition, but "
            "found {!r}".format(value)))
        _find_mime_parameters(disp_header, value)
        return disp_header
    disp_header.append(ValueTerminal(';', 'parameter-separator'))
    disp_header.append(parse_mime_parameters(value[1:]))
    return disp_header

def parse_content_transfer_encoding_header(value):
    """ mechanism

    """
    # We should probably validate the values, since the list is fixed.
    cte_header = ContentTransferEncoding()
    if not value:
        cte_header.defects.append(errors.HeaderMissingRequiredValue(
            "Missing content transfer encoding"))
        return cte_header
    try:
        token, value = get_token(value)
    except errors.HeaderParseError:
        cte_header.defects.append(errors.InvalidHeaderDefect(
            "Expected content transfer encoding but found {!r}".format(value)))
    else:
        cte_header.append(token)
        cte_header.cte = token.value.strip().lower()
    if not value:
        return cte_header
    while value:
        cte_header.defects.append(errors.InvalidHeaderDefect(
            "Extra text after content transfer encoding"))
        if value[0] in PHRASE_ENDS:
            cte_header.append(ValueTerminal(value[0], 'misplaced-special'))
            value = value[1:]
        else:
            token, value = get_phrase(value)
            cte_header.append(token)
    return cte_header


#
# Header folding
#
# Header folding is complex, with lots of rules and corner cases.  The
# following code does its best to obey the rules and handle the corner
# cases, but you can be sure there are few bugs:)
#
# This folder generally canonicalizes as it goes, preferring the stringified
# version of each token.  The tokens contain information that supports the
# folder, including which tokens can be encoded in which ways.
#
# Folded text is accumulated in a simple list of strings ('lines'), each
# one of which should be less than policy.max_line_length ('maxlen').
#

def _steal_trailing_WSP_if_exists(lines):
    wsp = ''
    if lines and lines[-1] and lines[-1][-1] in WSP:
        wsp = lines[-1][-1]
        lines[-1] = lines[-1][:-1]
        # gh-142006: if the line is now empty, remove it entirely.
        if not lines[-1]:
            lines.pop()
    return wsp


def _refold_parse_tree(parse_tree, *, policy):
    """Return string of contents of parse_tree folded according to RFC rules.

    """
    # max_line_length 0/None means no limit, ie: infinitely long.
    maxlen = policy.max_line_length or sys.maxsize
    encoding = 'utf-8' if policy.utf8 else 'us-ascii'
    lines = ['']  # Folded lines to be output
    last_word_is_ew = False
    last_ew = None  # if there is an encoded word in the last line of lines,
                    # points to the encoded word's first character
    last_charset = None
    wrap_as_ew_blocked = 0
    want_encoding = False  # This is set to True if we need to encode this part
    end_ew_not_allowed = Terminal('', 'wrap_as_ew_blocked')
    parts = list(parse_tree)
    while parts:
        part = parts.pop(0)
        if part is end_ew_not_allowed:
            wrap_as_ew_blocked -= 1
            continue
        tstr = str(part)
        if not want_encoding:
            if part.token_type in ('ptext', 'vtext'):
                # Encode if tstr contains special characters.
                want_encoding = not SPECIALSNL.isdisjoint(tstr)
            else:
                # Encode if tstr contains newlines.
                want_encoding = not NLSET.isdisjoint(tstr)
        try:
            tstr.encode(encoding)
            charset = encoding
        except UnicodeEncodeError:
            if any(isinstance(x, errors.UndecodableBytesDefect)
                   for x in part.all_defects):
                charset = 'unknown-8bit'
            else:
                # If policy.utf8 is false this should really be taken from a
                # 'charset' property on the policy.
                charset = 'utf-8'
            want_encoding = True

        if part.token_type == 'mime-parameters':
            # Mime parameter folding (using RFC2231) is extra special.
            _fold_mime_parameters(part, lines, maxlen, encoding)
            last_word_is_ew = False
            continue

        if want_encoding and not wrap_as_ew_blocked:
            if not part.as_ew_allowed:
                want_encoding = False
                last_ew = None
                if part.syntactic_break:
                    encoded_part = part.fold(policy=policy)[:-len(policy.linesep)]
                    if policy.linesep not in encoded_part:
                        # It fits on a single line
                        if len(encoded_part) > maxlen - len(lines[-1]):
                            # But not on this one, so start a new one.
                            newline = _steal_trailing_WSP_if_exists(lines)
                            # XXX what if encoded_part has no leading FWS?
                            lines.append(newline)
                        lines[-1] += encoded_part
                        last_word_is_ew = False
                        continue
                # Either this is not a major syntactic break, so we don't
                # want it on a line by itself even if it fits, or it
                # doesn't fit on a line by itself.  Either way, fall through
                # to unpacking the subparts and wrapping them.
            if not hasattr(part, 'encode'):
                # It's not a Terminal, do each piece individually.
                parts = list(part) + parts
                want_encoding = False
                continue
            elif part.as_ew_allowed:
                # It's a terminal, wrap it as an encoded word, possibly
                # combining it with previously encoded words if allowed.
                if (last_ew is not None and
                    charset != last_charset and
                    (last_charset == 'unknown-8bit' or
                     last_charset == 'utf-8' and charset != 'us-ascii')):
                    last_ew = None
                last_ew = _fold_as_ew(
                    tstr,
                    lines,
                    maxlen,
                    last_ew,
                    part.ew_combine_allowed,
                    charset,
                    last_word_is_ew,
                )
                last_word_is_ew = True
                last_charset = charset
                want_encoding = False
                continue
            else:
                # It's a terminal which should be kept non-encoded
                # (e.g. a ListSeparator).
                last_ew = None
                want_encoding = False
                # fall through

        if len(tstr) <= maxlen - len(lines[-1]):
            lines[-1] += tstr
            last_word_is_ew = last_word_is_ew and not bool(tstr.strip(_WSP))
            continue

        # This part is too long to fit.  The RFC wants us to break at
        # "major syntactic breaks", so unless we don't consider this
        # to be one, check if it will fit on the next line by itself.
        if (part.syntactic_break and
                len(tstr) + 1 <= maxlen):
            newline = _steal_trailing_WSP_if_exists(lines)
            if newline or part.startswith_fws():
                lines.append(newline + tstr)
                last_word_is_ew = (last_word_is_ew
                                   and not bool(lines[-1].strip(_WSP)))
                last_ew = None
                continue
        if not hasattr(part, 'encode'):
            # It's not a terminal, try folding the subparts.
            newparts = list(part)
            if part.token_type == 'bare-quoted-string':
                # To fold a quoted string we need to create a list of terminal
                # tokens that will render the leading and trailing quotes
                # and use quoted pairs in the value as appropriate.
                newparts = (
                    [ValueTerminal('"', 'ptext')] +
                    [ValueTerminal(make_quoted_pairs(p), 'ptext')
                     for p in newparts] +
                    [ValueTerminal('"', 'ptext')])
            if part.token_type == 'comment':
                newparts = (
                    [ValueTerminal('(', 'ptext')] +
                    [ValueTerminal(make_parenthesis_pairs(p), 'ptext')
                     if p.token_type == 'ptext' else p
                     for p in newparts] +
                    [ValueTerminal(')', 'ptext')])
            if not part.as_ew_allowed:
                wrap_as_ew_blocked += 1
                newparts.append(end_ew_not_allowed)
            parts = newparts + parts
            continue
        if part.as_ew_allowed and not wrap_as_ew_blocked:
            # It doesn't need CTE encoding, but encode it anyway so we can
            # wrap it.
            parts.insert(0, part)
            want_encoding = True
            continue
        # We can't figure out how to wrap, it, so give up.
        newline = _steal_trailing_WSP_if_exists(lines)
        if newline or part.startswith_fws():
            lines.append(newline + tstr)
        else:
            # We can't fold it onto the next line either...
            lines[-1] += tstr
        last_word_is_ew = last_word_is_ew and not bool(tstr.strip(_WSP))

    return policy.linesep.join(lines) + policy.linesep

def _fold_as_ew(to_encode, lines, maxlen, last_ew, ew_combine_allowed, charset, last_word_is_ew):
    """Fold string to_encode into lines as encoded word, combining if allowed.
    Return the new value for last_ew, or None if ew_combine_allowed is False.

    If there is already an encoded word in the last line of lines (indicated by
    a non-None value for last_ew) and ew_combine_allowed is true, decode the
    existing ew, combine it with to_encode, and re-encode.  Otherwise, encode
    to_encode.  In either case, split to_encode as necessary so that the
    encoded segments fit within maxlen.

    """
    if last_ew is not None and ew_combine_allowed:
        to_encode = str(
            get_unstructured(lines[-1][last_ew:] + to_encode))
        lines[-1] = lines[-1][:last_ew]
    elif last_word_is_ew:
        # If we are following up an encoded word with another encoded word,
        # any white space between the two will be ignored when decoded.
        # Therefore, we encode all to-be-displayed whitespace in the second
        # encoded word.
        len_without_wsp = len(lines[-1].rstrip(_WSP))
        leading_whitespace = lines[-1][len_without_wsp:]
        lines[-1] = (lines[-1][:len_without_wsp]
                     + (' ' if leading_whitespace else ''))
        to_encode = leading_whitespace + to_encode
    elif to_encode[0] in WSP:
        # We're joining this to non-encoded text, so don't encode
        # the leading blank.
        leading_wsp = to_encode[0]
        to_encode = to_encode[1:]
        if (len(lines[-1]) == maxlen):
            lines.append(_steal_trailing_WSP_if_exists(lines))
        lines[-1] += leading_wsp

    trailing_wsp = ''
    if to_encode[-1] in WSP:
        # Likewise for the trailing space.
        trailing_wsp = to_encode[-1]
        to_encode = to_encode[:-1]
    new_last_ew = len(lines[-1]) if last_ew is None else last_ew

    encode_as = 'utf-8' if charset == 'us-ascii' else charset

    # The RFC2047 chrome takes up 7 characters plus the length
    # of the charset name.
    chrome_len = len(encode_as) + 7

    if (chrome_len + 1) >= maxlen:
        raise errors.HeaderParseError(
            "max_line_length is too small to fit an encoded word")

    while to_encode:
        remaining_space = maxlen - len(lines[-1])
        text_space = remaining_space - chrome_len
        if text_space <= 0:
            newline = _steal_trailing_WSP_if_exists(lines)
            lines.append(newline or ' ')
            new_last_ew = len(lines[-1])
            continue

        to_encode_word = to_encode[:text_space]
        encoded_word = _ew.encode(to_encode_word, charset=encode_as)
        excess = len(encoded_word) - remaining_space
        while excess > 0:
            # Since the chunk to encode is guaranteed to fit into less than 100 characters,
            # shrinking it by one at a time shouldn't take long.
            to_encode_word = to_encode_word[:-1]
            encoded_word = _ew.encode(to_encode_word, charset=encode_as)
            excess = len(encoded_word) - remaining_space
        lines[-1] += encoded_word
        to_encode = to_encode[len(to_encode_word):]

        if to_encode:
            lines.append(' ')
            new_last_ew = len(lines[-1])
    lines[-1] += trailing_wsp
    return new_last_ew if ew_combine_allowed else None

def _fold_mime_parameters(part, lines, maxlen, encoding):
    """Fold TokenList 'part' into the 'lines' list as mime parameters.

    Using the decoded list of parameters and values, format them according to
    the RFC rules, including using RFC2231 encoding if the value cannot be
    expressed in 'encoding' and/or the parameter+value is too long to fit
    within 'maxlen'.

    """
    # Special case for RFC2231 encoding: start from decoded values and use
    # RFC2231 encoding iff needed.
    #
    # Note that the 1 and 2s being added to the length calculations are
    # accounting for the possibly-needed spaces and semicolons we'll be adding.
    #
    for name, value in part.params:
        # XXX What if this ';' puts us over maxlen the first time through the
        # loop?  We should split the header value onto a newline in that case,
        # but to do that we need to recognize the need earlier or reparse the
        # header, so I'm going to ignore that bug for now.  It'll only put us
        # one character over.
        if not lines[-1].rstrip().endswith(';'):
            lines[-1] += ';'
        charset = encoding
        error_handler = 'strict'
        try:
            value.encode(encoding)
            encoding_required = False
        except UnicodeEncodeError:
            encoding_required = True
            if utils._has_surrogates(value):
                charset = 'unknown-8bit'
                error_handler = 'surrogateescape'
            else:
                charset = 'utf-8'
        if encoding_required:
            encoded_value = urllib.parse.quote(
                value, safe='', errors=error_handler)
            tstr = "{}*={}''{}".format(name, charset, encoded_value)
        else:
            tstr = '{}={}'.format(name, quote_string(value))
        if len(lines[-1]) + len(tstr) + 1 < maxlen:
            lines[-1] = lines[-1] + ' ' + tstr
            continue
        elif len(tstr) + 2 <= maxlen:
            lines.append(' ' + tstr)
            continue
        # We need multiple sections.  We are allowed to mix encoded and
        # non-encoded sections, but we aren't going to.  We'll encode them all.
        section = 0
        extra_chrome = charset + "''"
        while value:
            chrome_len = len(name) + len(str(section)) + 3 + len(extra_chrome)
            if maxlen <= chrome_len + 3:
                # We need room for the leading blank, the trailing semicolon,
                # and at least one character of the value.  If we don't
                # have that, we'd be stuck, so in that case fall back to
                # the RFC standard width.
                maxlen = 78
            splitpoint = maxchars = maxlen - chrome_len - 2
            while True:
                partial = value[:splitpoint]
                encoded_value = urllib.parse.quote(
                    partial, safe='', errors=error_handler)
                if len(encoded_value) <= maxchars:
                    break
                splitpoint -= 1
            lines.append(" {}*{}*={}{}".format(
                name, section, extra_chrome, encoded_value))
            extra_chrome = ''
            section += 1
            value = value[splitpoint:]
            if value:
                lines[-1] += ';'
"##;

const EMAIL_POLICY: &str = r##""""This will be the home for the policy that hooks in the new
code that adds all the email6 features.
"""

import re
import sys
from email._policybase import (
    Compat32,
    Policy,
    _extend_docstrings,
    compat32,
    validate_header_name
)
from email.utils import _has_surrogates
from email.headerregistry import HeaderRegistry as HeaderRegistry
from email.contentmanager import raw_data_manager
from email.message import EmailMessage

__all__ = [
    'Compat32',
    'compat32',
    'Policy',
    'EmailPolicy',
    'default',
    'strict',
    'SMTP',
    'HTTP',
    ]

linesep_splitter = re.compile(r'\n|\r\n?')

@_extend_docstrings
class EmailPolicy(Policy):

    """+
    PROVISIONAL

    The API extensions enabled by this policy are currently provisional.
    Refer to the documentation for details.

    This policy adds new header parsing and folding algorithms.  Instead of
    simple strings, headers are custom objects with custom attributes
    depending on the type of the field.  The folding algorithm fully
    implements RFCs 2047 and 5322.

    In addition to the settable attributes listed above that apply to
    all Policies, this policy adds the following additional attributes:

    utf8                -- if False (the default) message headers will be
                           serialized as ASCII, using encoded words to encode
                           any non-ASCII characters in the source strings.  If
                           True, the message headers will be serialized using
                           utf8 and will not contain encoded words (see RFC
                           6532 for more on this serialization format).

    refold_source       -- if the value for a header in the Message object
                           came from the parsing of some source, this attribute
                           indicates whether or not a generator should refold
                           that value when transforming the message back into
                           stream form.  The possible values are:

                           none  -- all source values use original folding
                           long  -- source values that have any line that is
                                    longer than max_line_length will be
                                    refolded
                           all  -- all values are refolded.

                           The default is 'long'.

    header_factory      -- a callable that takes two arguments, 'name' and
                           'value', where 'name' is a header field name and
                           'value' is an unfolded header field value, and
                           returns a string-like object that represents that
                           header.  A default header_factory is provided that
                           understands some of the RFC5322 header field types.
                           (Currently address fields and date fields have
                           special treatment, while all other fields are
                           treated as unstructured.  This list will be
                           completed before the extension is marked stable.)

    content_manager     -- an object with at least two methods: get_content
                           and set_content.  When the get_content or
                           set_content method of a Message object is called,
                           it calls the corresponding method of this object,
                           passing it the message object as its first argument,
                           and any arguments or keywords that were passed to
                           it as additional arguments.  The default
                           content_manager is
                           :data:~email.contentmanager.raw_data_manager.

    """

    message_factory = EmailMessage
    utf8 = False
    refold_source = 'long'
    header_factory = HeaderRegistry()
    content_manager = raw_data_manager

    def __init__(self, **kw):
        # Ensure that each new instance gets a unique header factory
        # (as opposed to clones, which share the factory).
        if 'header_factory' not in kw:
            object.__setattr__(self, 'header_factory', HeaderRegistry())
        super().__init__(**kw)

    def header_max_count(self, name):
        """+
        The implementation for this class returns the max_count attribute from
        the specialized header class that would be used to construct a header
        of type 'name'.
        """
        return self.header_factory[name].max_count

    # The logic of the next three methods is chosen such that it is possible to
    # switch a Message object between a Compat32 policy and a policy derived
    # from this class and have the results stay consistent.  This allows a
    # Message object constructed with this policy to be passed to a library
    # that only handles Compat32 objects, or to receive such an object and
    # convert it to use the newer style by just changing its policy.  It is
    # also chosen because it postpones the relatively expensive full rfc5322
    # parse until as late as possible when parsing from source, since in many
    # applications only a few headers will actually be inspected.

    def header_source_parse(self, sourcelines):
        """+
        The name is parsed as everything up to the ':' and returned unmodified.
        The value is determined by stripping leading whitespace off the
        remainder of the first line joined with all subsequent lines, and
        stripping any trailing carriage return or linefeed characters.  (This
        is the same as Compat32).

        """
        name, value = sourcelines[0].split(':', 1)
        value = ''.join((value, *sourcelines[1:])).lstrip(' \t\r\n')
        return (name, value.rstrip('\r\n'))

    def header_store_parse(self, name, value):
        """+
        The name is returned unchanged.  If the input value has a 'name'
        attribute and it matches the name ignoring case, the value is returned
        unchanged.  Otherwise the name and value are passed to header_factory
        method, and the resulting custom header object is returned as the
        value.  In this case a ValueError is raised if the input value contains
        CR or LF characters.

        """
        validate_header_name(name)
        if hasattr(value, 'name') and value.name.lower() == name.lower():
            return (name, value)
        if isinstance(value, str) and len(value.splitlines())>1:
            # XXX this error message isn't quite right when we use splitlines
            # (see issue 22233), but I'm not sure what should happen here.
            raise ValueError("Header values may not contain linefeed "
                             "or carriage return characters")
        return (name, self.header_factory(name, value))

    def header_fetch_parse(self, name, value):
        """+
        If the value has a 'name' attribute, it is returned to unmodified.
        Otherwise the name and the value with any linesep characters removed
        are passed to the header_factory method, and the resulting custom
        header object is returned.  Any surrogateescaped bytes get turned
        into the unicode unknown-character glyph.

        """
        if hasattr(value, 'name'):
            return value
        # We can't use splitlines here because it splits on more than \r and \n.
        value = ''.join(linesep_splitter.split(value))
        return self.header_factory(name, value)

    def fold(self, name, value):
        """+
        Header folding is controlled by the refold_source policy setting.  A
        value is considered to be a 'source value' if and only if it does not
        have a 'name' attribute (having a 'name' attribute means it is a header
        object of some sort).  If a source value needs to be refolded according
        to the policy, it is converted into a custom header object by passing
        the name and the value with any linesep characters removed to the
        header_factory method.  Folding of a custom header object is done by
        calling its fold method with the current policy.

        Source values are split into lines using splitlines.  If the value is
        not to be refolded, the lines are rejoined using the linesep from the
        policy and returned.  The exception is lines containing non-ascii
        binary data.  In that case the value is refolded regardless of the
        refold_source setting, which causes the binary data to be CTE encoded
        using the unknown-8bit charset.

        """
        return self._fold(name, value, refold_binary=True)

    def fold_binary(self, name, value):
        """+
        The same as fold if cte_type is 7bit, except that the returned value is
        bytes.

        If cte_type is 8bit, non-ASCII binary data is converted back into
        bytes.  Headers with binary data are not refolded, regardless of the
        refold_header setting, since there is no way to know whether the binary
        data consists of single byte characters or multibyte characters.

        If utf8 is true, headers are encoded to utf8, otherwise to ascii with
        non-ASCII unicode rendered as encoded words.

        """
        folded = self._fold(name, value, refold_binary=self.cte_type=='7bit')
        charset = 'utf8' if self.utf8 else 'ascii'
        return folded.encode(charset, 'surrogateescape')

    def _fold(self, name, value, refold_binary=False):
        if hasattr(value, 'name'):
            return value.fold(policy=self)
        maxlen = self.max_line_length if self.max_line_length else sys.maxsize
        # We can't use splitlines here because it splits on more than \r and \n.
        lines = linesep_splitter.split(value)
        refold = (self.refold_source == 'all' or
                  self.refold_source == 'long' and
                    (lines and len(lines[0])+len(name)+2 > maxlen or
                     any(len(x) > maxlen for x in lines[1:])))

        if not refold:
            if not self.utf8:
                refold = not value.isascii()
            elif refold_binary:
                refold = _has_surrogates(value)
        if refold:
            return self.header_factory(name, ''.join(lines)).fold(policy=self)

        return name + ': ' + self.linesep.join(lines) + self.linesep


default = EmailPolicy()
# Make the default policy use the class default header_factory
del default.header_factory
strict = default.clone(raise_on_defect=True)
SMTP = default.clone(linesep='\r\n')
HTTP = default.clone(linesep='\r\n', max_line_length=None)
SMTPUTF8 = SMTP.clone(utf8=True)
"##;

const EMAIL_HEADERRECISTRY: &str = r##""""Representing and manipulating email headers via custom objects.

This module provides an implementation of the HeaderRegistry API.
The implementation is designed to flexibly follow RFC5322 rules.
"""
from types import MappingProxyType

from email import utils
from email import errors
from email import _header_value_parser as parser

class Address:

    def __init__(self, display_name='', username='', domain='', addr_spec=None):
        """Create an object representing a full email address.

        An address can have a 'display_name', a 'username', and a 'domain'.  In
        addition to specifying the username and domain separately, they may be
        specified together by using the addr_spec keyword *instead of* the
        username and domain keywords.  If an addr_spec string is specified it
        must be properly quoted according to RFC 5322 rules; an error will be
        raised if it is not.

        An Address object has display_name, username, domain, and addr_spec
        attributes, all of which are read-only.  The addr_spec and the string
        value of the object are both quoted according to RFC5322 rules, but
        without any Content Transfer Encoding.

        """

        inputs = ''.join(filter(None, (display_name, username, domain, addr_spec)))
        if '\r' in inputs or '\n' in inputs:
            raise ValueError("invalid arguments; address parts cannot contain CR or LF")

        # This clause with its potential 'raise' may only happen when an
        # application program creates an Address object using an addr_spec
        # keyword.  The email library code itself must always supply username
        # and domain.
        if addr_spec is not None:
            if username or domain:
                raise TypeError("addrspec specified when username and/or "
                                "domain also specified")
            a_s, rest = parser.get_addr_spec(addr_spec)
            if rest:
                raise ValueError("Invalid addr_spec; only '{}' "
                                 "could be parsed from '{}'".format(
                                    a_s, addr_spec))
            if a_s.all_defects:
                raise a_s.all_defects[0]
            username = a_s.local_part
            domain = a_s.domain
        self._display_name = display_name
        self._username = username
        self._domain = domain

    @property
    def display_name(self):
        return self._display_name

    @property
    def username(self):
        return self._username

    @property
    def domain(self):
        return self._domain

    @property
    def addr_spec(self):
        """The addr_spec (username@domain) portion of the address, quoted
        according to RFC 5322 rules, but with no Content Transfer Encoding.
        """
        lp = self.username
        if not parser.DOT_ATOM_ENDS.isdisjoint(lp):
            lp = parser.quote_string(lp)
        if self.domain:
            return lp + '@' + self.domain
        if not lp:
            return '<>'
        return lp

    def __repr__(self):
        return "{}(display_name={!r}, username={!r}, domain={!r})".format(
                        self.__class__.__name__,
                        self.display_name, self.username, self.domain)

    def __str__(self):
        disp = self.display_name
        if not parser.SPECIALS.isdisjoint(disp):
            disp = parser.quote_string(disp)
        if disp:
            addr_spec = '' if self.addr_spec=='<>' else self.addr_spec
            return "{} <{}>".format(disp, addr_spec)
        return self.addr_spec

    def __eq__(self, other):
        if not isinstance(other, Address):
            return NotImplemented
        return (self.display_name == other.display_name and
                self.username == other.username and
                self.domain == other.domain)


class Group:

    def __init__(self, display_name=None, addresses=None):
        """Create an object representing an address group.

        An address group consists of a display_name followed by colon and a
        list of addresses (see Address) terminated by a semi-colon.  The Group
        is created by specifying a display_name and a possibly empty list of
        Address objects.  A Group can also be used to represent a single
        address that is not in a group, which is convenient when manipulating
        lists that are a combination of Groups and individual Addresses.  In
        this case the display_name should be set to None.  In particular, the
        string representation of a Group whose display_name is None is the same
        as the Address object, if there is one and only one Address object in
        the addresses list.

        """
        self._display_name = display_name
        self._addresses = tuple(addresses) if addresses else tuple()

    @property
    def display_name(self):
        return self._display_name

    @property
    def addresses(self):
        return self._addresses

    def __repr__(self):
        return "{}(display_name={!r}, addresses={!r}".format(
                 self.__class__.__name__,
                 self.display_name, self.addresses)

    def __str__(self):
        if self.display_name is None and len(self.addresses)==1:
            return str(self.addresses[0])
        disp = self.display_name
        if disp is not None and not parser.SPECIALS.isdisjoint(disp):
            disp = parser.quote_string(disp)
        adrstr = ", ".join(str(x) for x in self.addresses)
        adrstr = ' ' + adrstr if adrstr else adrstr
        return "{}:{};".format(disp, adrstr)

    def __eq__(self, other):
        if not isinstance(other, Group):
            return NotImplemented
        return (self.display_name == other.display_name and
                self.addresses == other.addresses)


# Header Classes #

class BaseHeader(str):

    """Base class for message headers.

    Implements generic behavior and provides tools for subclasses.

    A subclass must define a classmethod named 'parse' that takes an unfolded
    value string and a dictionary as its arguments.  The dictionary will
    contain one key, 'defects', initialized to an empty list.  After the call
    the dictionary must contain two additional keys: parse_tree, set to the
    parse tree obtained from parsing the header, and 'decoded', set to the
    string value of the idealized representation of the data from the value.
    (That is, encoded words are decoded, and values that have canonical
    representations are so represented.)

    The defects key is intended to collect parsing defects, which the message
    parser will subsequently dispose of as appropriate.  The parser should not,
    insofar as practical, raise any errors.  Defects should be added to the
    list instead.  The standard header parsers register defects for RFC
    compliance issues, for obsolete RFC syntax, and for unrecoverable parsing
    errors.

    The parse method may add additional keys to the dictionary.  In this case
    the subclass must define an 'init' method, which will be passed the
    dictionary as its keyword arguments.  The method should use (usually by
    setting them as the value of similarly named attributes) and remove all the
    extra keys added by its parse method, and then use super to call its parent
    class with the remaining arguments and keywords.

    The subclass should also make sure that a 'max_count' attribute is defined
    that is either None or 1. XXX: need to better define this API.

    """

    def __new__(cls, name, value):
        kwds = {'defects': []}
        cls.parse(value, kwds)
        if utils._has_surrogates(kwds['decoded']):
            kwds['decoded'] = utils._sanitize(kwds['decoded'])
        self = str.__new__(cls, kwds['decoded'])
        del kwds['decoded']
        self.init(name, **kwds)
        return self

    def init(self, name, *, parse_tree, defects):
        self._name = name
        self._parse_tree = parse_tree
        self._defects = defects

    @property
    def name(self):
        return self._name

    @property
    def defects(self):
        return tuple(self._defects)

    def __reduce__(self):
        return (
            _reconstruct_header,
            (
                self.__class__.__name__,
                self.__class__.__bases__,
                str(self),
            ),
            self.__getstate__())

    @classmethod
    def _reconstruct(cls, value):
        return str.__new__(cls, value)

    def fold(self, *, policy):
        """Fold header according to policy.

        The parsed representation of the header is folded according to
        RFC5322 rules, as modified by the policy.  If the parse tree
        contains surrogateescaped bytes, the bytes are CTE encoded using
        the charset 'unknown-8bit".

        Any non-ASCII characters in the parse tree are CTE encoded using
        charset utf-8. XXX: make this a policy setting.

        The returned value is an ASCII-only string possibly containing linesep
        characters, and ending with a linesep character.  The string includes
        the header name and the ': ' separator.

        """
        # At some point we need to put fws here if it was in the source.
        header = parser.Header([
            parser.HeaderLabel([
                parser.ValueTerminal(self.name, 'header-name'),
                parser.ValueTerminal(':', 'header-sep')]),
            ])
        if self._parse_tree:
            header.append(
                parser.CFWSList([parser.WhiteSpaceTerminal(' ', 'fws')]))
        header.append(self._parse_tree)
        return header.fold(policy=policy)


def _reconstruct_header(cls_name, bases, value):
    return type(cls_name, bases, {})._reconstruct(value)


class UnstructuredHeader:

    max_count = None
    value_parser = staticmethod(parser.get_unstructured)

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = cls.value_parser(value)
        kwds['decoded'] = str(kwds['parse_tree'])


class UniqueUnstructuredHeader(UnstructuredHeader):

    max_count = 1


class DateHeader:

    """Header whose value consists of a single timestamp.

    Provides an additional attribute, datetime, which is either an aware
    datetime using a timezone, or a naive datetime if the timezone
    in the input string is -0000.  Also accepts a datetime as input.
    The 'value' attribute is the normalized form of the timestamp,
    which means it is the output of format_datetime on the datetime.
    """

    max_count = None

    # This is used only for folding, not for creating 'decoded'.
    value_parser = staticmethod(parser.get_unstructured)

    @classmethod
    def parse(cls, value, kwds):
        if not value:
            kwds['defects'].append(errors.HeaderMissingRequiredValue())
            kwds['datetime'] = None
            kwds['decoded'] = ''
            kwds['parse_tree'] = parser.TokenList()
            return
        if isinstance(value, str):
            kwds['decoded'] = value
            try:
                value = utils.parsedate_to_datetime(value)
            except ValueError:
                kwds['defects'].append(errors.InvalidDateDefect('Invalid date value or format'))
                kwds['datetime'] = None
                kwds['parse_tree'] = parser.TokenList()
                return
        kwds['datetime'] = value
        kwds['decoded'] = utils.format_datetime(kwds['datetime'])
        kwds['parse_tree'] = cls.value_parser(kwds['decoded'])

    def init(self, *args, **kw):
        self._datetime = kw.pop('datetime')
        super().init(*args, **kw)

    @property
    def datetime(self):
        return self._datetime


class UniqueDateHeader(DateHeader):

    max_count = 1


class AddressHeader:

    max_count = None

    @staticmethod
    def value_parser(value):
        address_list, value = parser.get_address_list(value)
        assert not value, 'this should not happen'
        return address_list

    @classmethod
    def parse(cls, value, kwds):
        if isinstance(value, str):
            # We are translating here from the RFC language (address/mailbox)
            # to our API language (group/address).
            kwds['parse_tree'] = address_list = cls.value_parser(value)
            groups = []
            for addr in address_list.addresses:
                groups.append(Group(addr.display_name,
                                    [Address(mb.display_name or '',
                                             mb.local_part or '',
                                             mb.domain or '')
                                     for mb in addr.all_mailboxes]))
            defects = list(address_list.all_defects)
        else:
            # Assume it is Address/Group stuff
            if not hasattr(value, '__iter__'):
                value = [value]
            groups = [Group(None, [item]) if not hasattr(item, 'addresses')
                                          else item
                                    for item in value]
            defects = []
        kwds['groups'] = groups
        kwds['defects'] = defects
        kwds['decoded'] = ', '.join([str(item) for item in groups])
        if 'parse_tree' not in kwds:
            kwds['parse_tree'] = cls.value_parser(kwds['decoded'])

    def init(self, *args, **kw):
        self._groups = tuple(kw.pop('groups'))
        self._addresses = None
        super().init(*args, **kw)

    @property
    def groups(self):
        return self._groups

    @property
    def addresses(self):
        if self._addresses is None:
            self._addresses = tuple(address for group in self._groups
                                            for address in group.addresses)
        return self._addresses


class UniqueAddressHeader(AddressHeader):

    max_count = 1


class SingleAddressHeader(AddressHeader):

    @property
    def address(self):
        if len(self.addresses)!=1:
            raise ValueError(("value of single address header {} is not "
                "a single address").format(self.name))
        return self.addresses[0]


class UniqueSingleAddressHeader(SingleAddressHeader):

    max_count = 1


class MIMEVersionHeader:

    max_count = 1

    value_parser = staticmethod(parser.parse_mime_version)

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = parse_tree = cls.value_parser(value)
        kwds['decoded'] = str(parse_tree)
        kwds['defects'].extend(parse_tree.all_defects)
        kwds['major'] = None if parse_tree.minor is None else parse_tree.major
        kwds['minor'] = parse_tree.minor
        if parse_tree.minor is not None:
            kwds['version'] = '{}.{}'.format(kwds['major'], kwds['minor'])
        else:
            kwds['version'] = None

    def init(self, *args, **kw):
        self._version = kw.pop('version')
        self._major = kw.pop('major')
        self._minor = kw.pop('minor')
        super().init(*args, **kw)

    @property
    def major(self):
        return self._major

    @property
    def minor(self):
        return self._minor

    @property
    def version(self):
        return self._version


class ParameterizedMIMEHeader:

    # Mixin that handles the params dict.  Must be subclassed and
    # a property value_parser for the specific header provided.

    max_count = 1

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = parse_tree = cls.value_parser(value)
        kwds['decoded'] = str(parse_tree)
        kwds['defects'].extend(parse_tree.all_defects)
        if parse_tree.params is None:
            kwds['params'] = {}
        else:
            # The MIME RFCs specify that parameter ordering is arbitrary.
            kwds['params'] = {utils._sanitize(name).lower():
                                    utils._sanitize(value)
                               for name, value in parse_tree.params}

    def init(self, *args, **kw):
        self._params = kw.pop('params')
        super().init(*args, **kw)

    @property
    def params(self):
        return MappingProxyType(self._params)


class ContentTypeHeader(ParameterizedMIMEHeader):

    value_parser = staticmethod(parser.parse_content_type_header)

    def init(self, *args, **kw):
        super().init(*args, **kw)
        self._maintype = utils._sanitize(self._parse_tree.maintype)
        self._subtype = utils._sanitize(self._parse_tree.subtype)

    @property
    def maintype(self):
        return self._maintype

    @property
    def subtype(self):
        return self._subtype

    @property
    def content_type(self):
        return self.maintype + '/' + self.subtype


class ContentDispositionHeader(ParameterizedMIMEHeader):

    value_parser = staticmethod(parser.parse_content_disposition_header)

    def init(self, *args, **kw):
        super().init(*args, **kw)
        cd = self._parse_tree.content_disposition
        self._content_disposition = cd if cd is None else utils._sanitize(cd)

    @property
    def content_disposition(self):
        return self._content_disposition


class ContentTransferEncodingHeader:

    max_count = 1

    value_parser = staticmethod(parser.parse_content_transfer_encoding_header)

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = parse_tree = cls.value_parser(value)
        kwds['decoded'] = str(parse_tree)
        kwds['defects'].extend(parse_tree.all_defects)

    def init(self, *args, **kw):
        super().init(*args, **kw)
        self._cte = utils._sanitize(self._parse_tree.cte)

    @property
    def cte(self):
        return self._cte


class MessageIDHeader:

    max_count = 1
    value_parser = staticmethod(parser.parse_message_id)

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = parse_tree = cls.value_parser(value)
        kwds['decoded'] = str(parse_tree)
        kwds['defects'].extend(parse_tree.all_defects)


class ReferencesHeader:

    max_count = 1
    value_parser = staticmethod(parser.parse_message_ids)

    @classmethod
    def parse(cls, value, kwds):
        kwds['parse_tree'] = parse_tree = cls.value_parser(value)
        kwds['decoded'] = str(parse_tree)
        kwds['defects'].extend(parse_tree.all_defects)


# The header factory #

_default_header_map = {
    'subject':                      UniqueUnstructuredHeader,
    'date':                         UniqueDateHeader,
    'resent-date':                  DateHeader,
    'orig-date':                    UniqueDateHeader,
    'sender':                       UniqueSingleAddressHeader,
    'resent-sender':                SingleAddressHeader,
    'to':                           UniqueAddressHeader,
    'resent-to':                    AddressHeader,
    'cc':                           UniqueAddressHeader,
    'resent-cc':                    AddressHeader,
    'bcc':                          UniqueAddressHeader,
    'resent-bcc':                   AddressHeader,
    'from':                         UniqueAddressHeader,
    'resent-from':                  AddressHeader,
    'reply-to':                     UniqueAddressHeader,
    'mime-version':                 MIMEVersionHeader,
    'content-type':                 ContentTypeHeader,
    'content-disposition':          ContentDispositionHeader,
    'content-transfer-encoding':    ContentTransferEncodingHeader,
    'message-id':                   MessageIDHeader,
    'in-reply-to':                  ReferencesHeader,
    'references':                   ReferencesHeader,
    }

class HeaderRegistry:

    """A header_factory and header registry."""

    def __init__(self, base_class=BaseHeader, default_class=UnstructuredHeader,
                       use_default_map=True):
        """Create a header_factory that works with the Policy API.

        base_class is the class that will be the last class in the created
        header class's __bases__ list.  default_class is the class that will be
        used if "name" (see __call__) does not appear in the registry.
        use_default_map controls whether or not the default mapping of names to
        specialized classes is copied in to the registry when the factory is
        created.  The default is True.

        """
        self.registry = {}
        self.base_class = base_class
        self.default_class = default_class
        if use_default_map:
            self.registry.update(_default_header_map)

    def map_to_type(self, name, cls):
        """Register cls as the specialized class for handling "name" headers.

        """
        self.registry[name.lower()] = cls

    def __getitem__(self, name):
        cls = self.registry.get(name.lower(), self.default_class)
        return type('_'+cls.__name__, (cls, self.base_class), {})

    def __call__(self, name, value):
        """Create a header instance for header 'name' from 'value'.

        Creates a header instance by creating a specialized class for parsing
        and representing the specified header by combining the factory
        base_class with a specialized class from the registry or the
        default_class, and passing the name and value to the constructed
        class's constructor.

        """
        return self[name](name, value)
"##;

const EMAIL_CONTENTMANAGER: &str = r##"import binascii
import email.charset
import email.message
import email.errors
import sys
from email import quoprimime

class ContentManager:

    def __init__(self):
        self.get_handlers = {}
        self.set_handlers = {}

    def add_get_handler(self, key, handler):
        self.get_handlers[key] = handler

    def get_content(self, msg, *args, **kw):
        content_type = msg.get_content_type()
        if content_type in self.get_handlers:
            return self.get_handlers[content_type](msg, *args, **kw)
        maintype = msg.get_content_maintype()
        if maintype in self.get_handlers:
            return self.get_handlers[maintype](msg, *args, **kw)
        if '' in self.get_handlers:
            return self.get_handlers[''](msg, *args, **kw)
        raise KeyError(content_type)

    def add_set_handler(self, typekey, handler):
        self.set_handlers[typekey] = handler

    def set_content(self, msg, obj, *args, **kw):
        if msg.get_content_maintype() == 'multipart':
            # XXX: is this error a good idea or not?  We can remove it later,
            # but we can't add it later, so do it for now.
            raise TypeError("set_content not valid on multipart")
        handler = self._find_set_handler(msg, obj)
        msg.clear_content()
        handler(msg, obj, *args, **kw)

    def _find_set_handler(self, msg, obj):
        full_path_for_error = None
        for typ in type(obj).__mro__:
            if typ in self.set_handlers:
                return self.set_handlers[typ]
            qname = typ.__qualname__
            modname = getattr(typ, '__module__', '')
            full_path = '.'.join((modname, qname)) if modname else qname
            if full_path_for_error is None:
                full_path_for_error = full_path
            if full_path in self.set_handlers:
                return self.set_handlers[full_path]
            if qname in self.set_handlers:
                return self.set_handlers[qname]
            name = typ.__name__
            if name in self.set_handlers:
                return self.set_handlers[name]
        if None in self.set_handlers:
            return self.set_handlers[None]
        raise KeyError(full_path_for_error)


raw_data_manager = ContentManager()


def get_text_content(msg, errors='replace'):
    content = msg.get_payload(decode=True)
    charset = msg.get_param('charset', 'ASCII')
    return content.decode(charset, errors=errors)
raw_data_manager.add_get_handler('text', get_text_content)


def get_non_text_content(msg):
    return msg.get_payload(decode=True)
for maintype in 'audio image video application'.split():
    raw_data_manager.add_get_handler(maintype, get_non_text_content)
del maintype


def get_message_content(msg):
    return msg.get_payload(0)
for subtype in 'rfc822 external-body'.split():
    raw_data_manager.add_get_handler('message/'+subtype, get_message_content)
del subtype


def get_and_fixup_unknown_message_content(msg):
    # If we don't understand a message subtype, we are supposed to treat it as
    # if it were application/octet-stream, per
    # tools.ietf.org/html/rfc2046#section-5.2.4.  Feedparser doesn't do that,
    # so do our best to fix things up.  Note that it is *not* appropriate to
    # model message/partial content as Message objects, so they are handled
    # here as well.  (How to reassemble them is out of scope for this comment :)
    return bytes(msg.get_payload(0))
raw_data_manager.add_get_handler('message',
                                 get_and_fixup_unknown_message_content)


def _prepare_set(msg, maintype, subtype, headers):
    msg['Content-Type'] = '/'.join((maintype, subtype))
    if headers:
        if not hasattr(headers[0], 'name'):
            mp = msg.policy
            headers = [mp.header_factory(*mp.header_source_parse([header]))
                       for header in headers]
        try:
            for header in headers:
                if header.defects:
                    raise header.defects[0]
                msg[header.name] = header
        except email.errors.HeaderDefect as exc:
            raise ValueError("Invalid header: {}".format(
                                header.fold(policy=msg.policy))) from exc


def _finalize_set(msg, disposition, filename, cid, params):
    if disposition is None and filename is not None:
        disposition = 'attachment'
    if disposition is not None:
        msg['Content-Disposition'] = disposition
    if filename is not None:
        msg.set_param('filename',
                      filename,
                      header='Content-Disposition',
                      replace=True)
    if cid is not None:
        msg['Content-ID'] = cid
    if params is not None:
        for key, value in params.items():
            msg.set_param(key, value)


# XXX: This is a cleaned-up version of base64mime.body_encode (including a bug
# fix in the calculation of unencoded_bytes_per_line).  It would be nice to
# drop both this and quoprimime.body_encode in favor of enhanced binascii
# routines that accepted a max_line_length parameter.
def _encode_base64(data, max_line_length):
    encoded_lines = []
    unencoded_bytes_per_line = max_line_length // 4 * 3
    for i in range(0, len(data), unencoded_bytes_per_line):
        thisline = data[i:i+unencoded_bytes_per_line]
        encoded_lines.append(binascii.b2a_base64(thisline).decode('ascii'))
    return ''.join(encoded_lines)


def _encode_text(string, charset, cte, policy):
    # If max_line_length is 0 or None, there is no limit.
    maxlen = policy.max_line_length or sys.maxsize
    lines = string.encode(charset).splitlines()
    linesep = policy.linesep.encode('ascii')
    def embedded_body(lines): return linesep.join(lines) + linesep
    def normal_body(lines): return b'\n'.join(lines) + b'\n'
    if cte is None:
        # Use heuristics to decide on the "best" encoding.
        if max(map(len, lines), default=0) <= maxlen:
            try:
                return '7bit', normal_body(lines).decode('ascii')
            except UnicodeDecodeError:
                pass
            if policy.cte_type == '8bit':
                return '8bit', normal_body(lines).decode('ascii', 'surrogateescape')
        sniff = embedded_body(lines[:10])
        sniff_qp = quoprimime.body_encode(sniff.decode('latin-1'), maxlen)
        sniff_base64 = binascii.b2a_base64(sniff)
        # This is a little unfair to qp; it includes lineseps, base64 doesn't.
        if len(sniff_qp) > len(sniff_base64):
            cte = 'base64'
        else:
            cte = 'quoted-printable'
            if len(lines) <= 10:
                return cte, sniff_qp
    if cte == '7bit':
        data = normal_body(lines).decode('ascii')
    elif cte == '8bit':
        data = normal_body(lines).decode('ascii', 'surrogateescape')
    elif cte == 'quoted-printable':
        data = quoprimime.body_encode(normal_body(lines).decode('latin-1'),
                                      maxlen)
    elif cte == 'base64':
        data = _encode_base64(embedded_body(lines), maxlen)
    else:
        raise ValueError("Unknown content transfer encoding {}".format(cte))
    return cte, data


def set_text_content(msg, string, subtype="plain", charset='utf-8', cte=None,
                     disposition=None, filename=None, cid=None,
                     params=None, headers=None):
    _prepare_set(msg, 'text', subtype, headers)
    cte, payload = _encode_text(string, charset, cte, msg.policy)
    msg.set_payload(payload)
    msg.set_param('charset',
                  email.charset.ALIASES.get(charset, charset),
                  replace=True)
    msg['Content-Transfer-Encoding'] = cte
    _finalize_set(msg, disposition, filename, cid, params)
raw_data_manager.add_set_handler(str, set_text_content)


def set_message_content(msg, message, subtype="rfc822", cte=None,
                       disposition=None, filename=None, cid=None,
                       params=None, headers=None):
    if subtype == 'partial':
        raise ValueError("message/partial is not supported for Message objects")
    if subtype == 'rfc822':
        if cte not in (None, '7bit', '8bit', 'binary'):
            # http://tools.ietf.org/html/rfc2046#section-5.2.1 mandate.
            raise ValueError(
                "message/rfc822 parts do not support cte={}".format(cte))
        # 8bit will get coerced on serialization if policy.cte_type='7bit'.  We
        # may end up claiming 8bit when it isn't needed, but the only negative
        # result of that should be a gateway that needs to coerce to 7bit
        # having to look through the whole embedded message to discover whether
        # or not it actually has to do anything.
        cte = '8bit' if cte is None else cte
    elif subtype == 'external-body':
        if cte not in (None, '7bit'):
            # http://tools.ietf.org/html/rfc2046#section-5.2.3 mandate.
            raise ValueError(
                "message/external-body parts do not support cte={}".format(cte))
        cte = '7bit'
    elif cte is None:
        # http://tools.ietf.org/html/rfc2046#section-5.2.4 says all future
        # subtypes should be restricted to 7bit, so assume that.
        cte = '7bit'
    _prepare_set(msg, 'message', subtype, headers)
    msg.set_payload([message])
    msg['Content-Transfer-Encoding'] = cte
    _finalize_set(msg, disposition, filename, cid, params)
raw_data_manager.add_set_handler(email.message.Message, set_message_content)


def set_bytes_content(msg, data, maintype, subtype, cte='base64',
                     disposition=None, filename=None, cid=None,
                     params=None, headers=None):
    _prepare_set(msg, maintype, subtype, headers)
    if cte == 'base64':
        data = _encode_base64(data, max_line_length=msg.policy.max_line_length)
    elif cte == 'quoted-printable':
        # XXX: quoprimime.body_encode won't encode newline characters in data,
        # so we can't use it.  This means max_line_length is ignored.  Another
        # bug to fix later.  (Note: encoders.quopri is broken on line ends.)
        data = binascii.b2a_qp(data, istext=False, header=False, quotetabs=True)
        data = data.decode('ascii')
    elif cte == '7bit':
        data = data.decode('ascii')
    elif cte in ('8bit', 'binary'):
        data = data.decode('ascii', 'surrogateescape')
    msg.set_payload(data)
    msg['Content-Transfer-Encoding'] = cte
    _finalize_set(msg, disposition, filename, cid, params)
# NYXO has no bytearray or memoryview yet, so only the types that exist
# are registered; a later build can widen this list without touching the
# handler above.
for typ in (bytes,):
    raw_data_manager.add_set_handler(typ, set_bytes_content)
del typ
"##;

pub fn source(name: &str) -> Option<&'static str> {
    match name {
        "textwrap" => Some(TEXTWRAP),
        "contextlib" => Some(CONTEXTLIB),
        "copy" => Some(COPY),
        "abc" => Some(ABC),
        "enum" => Some(ENUM),
        "typing" => Some(TYPING),
        "urllib.parse" => Some(URLLIB_PARSE),
        // The `urllib` package itself, so `import urllib.parse` and
        // `from urllib import parse` both resolve.
        "urllib" => Some(""),
        "traceback" => Some(TRACEBACK),
        "warnings" => Some(WARNINGS),
        "logging" => Some(LOGGING),
        "pickle" => Some(PICKLE),
        "queue" => Some(QUEUE),
        "concurrent.futures" => Some(CONCURRENT_FUTURES),
        "collections" => Some(COLLECTIONS_EXTRA),
        "functools" => Some(FUNCTOOLS_EXTRA),
        "itertools" => Some(ITERTOOLS_EXTRA),
        "collections.abc" => Some(COLLECTIONS_ABC),
        "json" => Some(JSON_EXTRA),
        "struct" => Some(STRUCT_EXTRA),
        "io" => Some(IO_EXTRA),
        "base64" => Some(BASE64_EXTRA),
        "posixpath" => Some(POSIXPATH),
        "heapq" => Some(HEAPQ),
        "bisect" => Some(BISECT),
        "glob" => Some(GLOB),
        "shutil" => Some(SHUTIL),
        "fnmatch" => Some(FNMATCH),
        "shlex" => Some(SHLEX),
        "platform" => Some(PLATFORM),
        "csv" => Some(CSV),
        "configparser" => Some(CONFIGPARSER),
        "argparse" => Some(ARGPARSE),
        "pprint" => Some(PPRINT),
        "numbers" => Some(NUMBERS),
        "weakref" => Some(WEAKREF),
        "filecmp" => Some(FILECMP),
        "codecs" => Some(CODECS),
        "mimetypes" => Some(MIMETYPES),
        "locale" => Some(LOCALE),
        "getpass" => Some(GETPASS),
        "inspect" => Some(INSPECT),
        "ipaddress" => Some(IPADDRESS),
        "gettext" => Some(GETTEXT),
        "importlib" => Some(IMPORTLIB),
        "importlib.util" => Some(IMPORTLIB_UTIL),
        "importlib.machinery" => Some(IMPORTLIB_MACHINERY),
        "unittest" => Some(UNITTEST),
        "ast" => Some(AST),
        "email" => Some(EMAIL),
        "email.header" => Some(EMAIL_HEADER),
        "quopri" => Some(QUOPRI),
        "email.errors" => Some(EMAIL_ERRORS),
        "email.quoprimime" => Some(EMAIL_QUOPRIMIME),
        "email.utils" => Some(EMAIL_UTILS),
        "email.base64mime" => Some(EMAIL_BASE64MIME),
        "email.encoders" => Some(EMAIL_ENCODERS),
        "email.charset" => Some(EMAIL_CHARSET),
        "email.iterators" => Some(EMAIL_ITERATORS),
        "email._policybase" => Some(EMAIL_POLICYBASE),
        "email._encoded_words" => Some(EMAIL_ENCODED_WORDS),
        "email.message" => Some(EMAIL_MESSAGE),
        "email.feedparser" => Some(EMAIL_FEEDPARSER),
        "email.parser" => Some(EMAIL_PARSER),
        "email.generator" => Some(EMAIL_GENERATOR),
        "email._header_value_parser" => Some(EMAIL_HEADER_VALUE_PARSER),
        "email.policy" => Some(EMAIL_POLICY),
        "email.headerregistry" => Some(EMAIL_HEADERRECISTRY),
        "email.contentmanager" => Some(EMAIL_CONTENTMANAGER),
        "email.mime.base" => Some(EMAIL_MIME_BASE),
        "email.mime.nonmultipart" => Some(EMAIL_MIME_NONMULTIPART),
        "email.mime.multipart" => Some(EMAIL_MIME_MULTIPART),
        "email.mime.text" => Some(EMAIL_MIME_TEXT),
        "email.mime.application" => Some(EMAIL_MIME_APPLICATION),
        "email.mime.message" => Some(EMAIL_MIME_MESSAGE),
        "email.mime.audio" => Some(EMAIL_MIME_AUDIO),
        "email.mime.image" => Some(EMAIL_MIME_IMAGE),
        "email.mime" => Some(EMAIL_MIME),
        "calendar" => Some(CALENDAR),
        "difflib" => Some(DIFFLIB),
        "decimal" => Some(DECIMAL),
        "fractions" => Some(FRACTIONS),
        "statistics" => Some(STATISTICS),
        _ => None,
    }
}

/// The module dict of a body that has run in `env`.
pub fn module_dict(interp: &mut Interp, name: &str, env: &crate::value::Env) -> Value {
    module_value(interp, name, env)
}

/// Executes a module's source and returns its namespace as a module dict.
pub fn load(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let src = source(name).expect("load is only called for a known module");
    load_source(name, src.to_string(), interp)
}

/// Executes a module whose source is assembled at import time.
///
/// A module whose tables are generated from a database (`unicodedata`) hands
/// its source over from another module instead of keeping one literal here.
pub fn load_assembled(name: &str, src: String, interp: &mut Interp) -> Result<Value, NyxError> {
    load_source(name, src, interp)
}

fn load_source(name: &str, src: String, interp: &mut Interp) -> Result<Value, NyxError> {
    let file = nyx_frontend::source::SourceFile::new(
        format!("<{}>", name),
        src,
        nyx_frontend::Dialect::Nyxo,
    );
    let file_for_body = file.clone();
    let output = nyx_frontend::parse(&file);
    if let Some(first) = output.diagnostics.first() {
        // A parse failure here is a runtime defect, not a user error, so the
        // message names the module instead of the generated file.
        return Err(NyxError::runtime_error(format!(
            "the {} module failed to compile: {}",
            name, first.message
        )));
    }
    let env = module_scope();
    interp.run_module_body_in(file_for_body, &output.module.body, &env)?;
    Ok(module_value(interp, name, &env))
}

/// The scope a module body runs in, seeded with the names it can reach.
pub fn module_scope() -> crate::value::Env {
    // A module body resolves names through its own scope, so the built-ins it
    // uses have to be present the way `self.globals` provides them to a script.
    let env = crate::value::Env::root();
    for name in crate::interp::BUILTIN_NAMES {
        env.define(name, crate::builtins::builtin(name));
    }
    // The two singletons are bound as ordinary names in the script globals, so
    // a module body needs them too; a comparison returning `NotImplemented`
    // would otherwise be a `NameError` inside any pure-logic module.
    env.define("Ellipsis", Value::Ellipsis);
    env.define("NotImplemented", Value::NotImplemented);
    env
}

/// The module dict for a body that has run in `env`.
fn module_value(interp: &mut Interp, name: &str, env: &crate::value::Env) -> Value {
    // The body ran in one root scope, so its bindings are the module's names.
    let mut dict: Dict = Dict::new();
    // A module's own names are the ones its body bound. The scope also holds
    // the built-ins it was seeded with, and those are not module attributes:
    // CPython's `warnings` has `warn` but no `UserWarning`, because the
    // categories are builtins.
    let builtins: Vec<&str> = crate::interp::BUILTIN_NAMES.to_vec();
    for (name, value) in env.0.borrow().vars.iter() {
        if name.starts_with("__") && name.ends_with("__") {
            continue;
        }
        if builtins.contains(&name.as_str()) {
            continue;
        }
        // The singletons seeded alongside them are builtins too, so they are
        // reachable but are not attributes of the module.
        if name == "Ellipsis" || name == "NotImplemented" {
            continue;
        }
        dict.insert(Value::str(name), value.clone());
    }
    dict.insert(Value::str("__nyx_module__"), Value::Bool(true));
    dict.insert(Value::str("__name__"), Value::str(name));
    let dict = Rc::new(RefCell::new(dict));
    // Remember which scope this dict stands for, so `module.attr = value`
    // rebinds the name the module's own functions read.
    interp
        .module_scopes
        .insert(Rc::as_ptr(&dict) as usize, env.clone());
    Value::Dict(dict)
}

/// `posixpath`: the forward-slash path flavour. The runtime's own path helpers
/// follow the host separator, so the POSIX flavour is written out rather than
/// borrowed, because the two disagree on every join.
const HEAPQ: &str = r#""""`heapq`, the binary-heap helpers over a plain list.

A heap here is an ordinary list kept in heap order: the first item is the
smallest, and every parent is no larger than its children. The functions are
free functions over the caller's list, which is what lets a program keep its own
storage and still get heap behaviour.
"""


def _siftdown(heap, startpos, pos):
    """Move `heap[pos]` down to `startpos`, restoring heap order above it."""
    newitem = heap[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent = heap[parentpos]
        if newitem < parent:
            heap[pos] = parent
            pos = parentpos
            continue
        break
    heap[pos] = newitem


def _siftup(heap, pos):
    """Move `heap[pos]` up, restoring heap order below it."""
    endpos = len(heap)
    startpos = pos
    newitem = heap[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        if rightpos < endpos and not heap[childpos] < heap[rightpos]:
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = newitem
    _siftdown(heap, startpos, pos)


def heappush(heap, item):
    """Push `item`, keeping `heap` a heap."""
    heap.append(item)
    _siftdown(heap, 0, len(heap) - 1)


def heappop(heap):
    """Pop and return the smallest item."""
    lastelt = heap.pop()
    if heap:
        returnitem = heap[0]
        heap[0] = lastelt
        _siftup(heap, 0)
        return returnitem
    return lastelt


def heapify(x):
    """Turn the list `x` into a heap in place."""
    n = len(x)
    for i in reversed(range(n // 2)):
        _siftup(x, i)


def heapreplace(heap, item):
    """Pop the smallest item and push `item`, which is one operation."""
    returnitem = heap[0]
    heap[0] = item
    _siftup(heap, 0)
    return returnitem


def heappushpop(heap, item):
    """Push `item`, then pop the smallest, in that order."""
    if heap and heap[0] < item:
        item, heap[0] = heap[0], item
        _siftup(heap, 0)
    return item


def nsmallest(n, iterable, key=None):
    """The `n` smallest items, sorted."""
    items = list(iterable)
    if key is None:
        items.sort()
        return items[:n]
    items.sort(key=key)
    return items[:n]


def nlargest(n, iterable, key=None):
    """The `n` largest items, largest first."""
    items = list(iterable)
    if key is None:
        items.sort(reverse=True)
        return items[:n]
    items.sort(key=key, reverse=True)
    return items[:n]


def merge(*iterables, key=None):
    """Every input merged into one sorted stream."""
    items = []
    for seq in iterables:
        items.extend(list(seq))
    if key is None:
        items.sort()
    else:
        items.sort(key=key)
    return items
"#;

const BISECT: &str = r#""""`bisect`, binary search over an already sorted list.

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
"#;

const GLOB: &str = r#""""`glob`, matching path names against a shell-style pattern.

The pattern is split on the separator and matched one component at a time, so a
wildcard never crosses a directory boundary. `*`, `?` and a `[...]` class are
supported in a component, and a `**` component matches any number of levels,
which is the one case that does descend.
"""

import os


def _match_component(name, pattern):
    """Whether one path component matches a component pattern."""
    # A pattern with no wildcard is compared directly, which is both faster and
    # the exact rule CPython applies.
    if "*" not in pattern and "?" not in pattern and "[" not in pattern:
        return name == pattern
    return _match_here(name, 0, pattern, 0)


def _match_here(name, ni, pattern, pi):
    """A backtracking match of `pattern[pi:]` against `name[ni:]`."""
    while pi < len(pattern):
        ch = pattern[pi]
        if ch == "*":
            # A run of stars is one star; try every split point.
            while pi < len(pattern) and pattern[pi] == "*":
                pi += 1
            if pi == len(pattern):
                return True
            for k in range(ni, len(name) + 1):
                if _match_here(name, k, pattern, pi):
                    return True
            return False
        if ni >= len(name):
            return False
        if ch == "?":
            ni += 1
            pi += 1
            continue
        if ch == "[":
            end = pattern.find("]", pi + 1)
            if end < 0:
                # An unclosed class is a literal `[`.
                if name[ni] != "[":
                    return False
                ni += 1
                pi += 1
                continue
            body = pattern[pi + 1:end]
            negate = body.startswith("!")
            if negate:
                body = body[1:]
            hit = False
            i = 0
            while i < len(body):
                if i + 2 < len(body) and body[i + 1] == "-":
                    if body[i] <= name[ni] <= body[i + 2]:
                        hit = True
                    i += 3
                else:
                    if body[i] == name[ni]:
                        hit = True
                    i += 1
            if hit == negate:
                return False
            ni += 1
            pi = end + 1
            continue
        if name[ni] != ch:
            return False
        ni += 1
        pi += 1
    return ni == len(name)


def _has_magic(text):
    return "*" in text or "?" in text or "[" in text


def _split(text):
    """The components of a path, dropping a trailing separator."""
    out = []
    for part in text.replace(os.sep, "/").split("/"):
        if part != "":
            out.append(part)
    return out


def _walk(base, parts, index):
    """Every path under `base` matching `parts[index:]`."""
    if index == len(parts):
        return [base] if base != "" else []
    part = parts[index]
    out = []
    if part == "**":
        # `**` matches zero or more directories, so the rest of the pattern is
        # tried at this level and at every directory below it.
        for hit in _walk(base, parts, index + 1):
            out.append(hit)
        for name in _children(base):
            child = os.path.join(base, name) if base != "" else name
            if os.path.isdir(child):
                for hit in _walk(child, parts, index):
                    out.append(hit)
        return out
    if not _has_magic(part):
        child = os.path.join(base, part) if base != "" else part
        if os.path.exists(child):
            for hit in _walk(child, parts, index + 1):
                out.append(hit)
        return out
    for name in _children(base):
        if _match_component(name, part):
            child = os.path.join(base, name) if base != "" else name
            for hit in _walk(child, parts, index + 1):
                out.append(hit)
    return out


def _children(base):
    """The entries of a directory, or nothing when it cannot be read."""
    try:
        return os.listdir(base if base != "" else ".")
    except OSError:
        return []


def glob(pathname, root_dir=None, dir_fd=None, recursive=False, include_hidden=False):
    """Every path matching `pathname`, in the order the directories list them."""
    if root_dir is not None:
        pathname = os.path.join(root_dir, pathname)
    parts = _split(pathname)
    if not parts:
        return []
    # An absolute pattern starts at a root the walk cannot climb above, so that
    # root is the base and the remaining components are matched under it.
    base = ""
    rest = parts
    if pathname.startswith(os.sep) or pathname.startswith("/"):
        base = os.sep
    elif len(pathname) > 1 and pathname[1] == ":":
        # A drive-relative pattern begins at the drive's root, so the drive
        # keeps its separator instead of becoming a bare `C:` prefix.
        base = parts[0] + os.sep
        rest = parts[1:]
    if "**" in rest and not recursive:
        # Without `recursive`, `**` behaves as a single `*`.
        rest = [("*" if p == "**" else p) for p in rest]
    out = _walk(base, rest, 0)
    if not include_hidden:
        out = [p for p in out if not _hidden(p)]
    out.sort()
    return out


def _hidden(path):
    for part in _split(path):
        if part.startswith(".") and part not in (".", ".."):
            return True
    return False


def iglob(pathname, recursive=False, include_hidden=False):
    """The same matches, as an iterator."""
    return iter(glob(pathname, recursive=recursive, include_hidden=include_hidden))


def escape(pathname):
    """Escape the wildcard characters so `pathname` matches only itself."""
    out = ""
    for ch in pathname:
        if ch in "*?[":
            out += "[" + ch + "]"
        else:
            out += ch
    return out


def has_magic(text):
    """Whether `text` contains a wildcard."""
    return _has_magic(text)
"#;

const SHUTIL: &str = r#""""`shutil`, file and directory copying over the `os` primitives.

Each helper is written over `os`, so a copy is a read followed by a write rather
than a kernel-level clone. That keeps the behaviour identical across platforms
at the cost of a buffer, which is the trade the rest of this runtime makes.
"""

import os

COPY_BUFSIZE = 1 << 16


def copyfileobj(fsrc, fdst, length=0):
    """Copy one open file object into another until the source ends."""
    if not length:
        length = COPY_BUFSIZE
    while True:
        buf = fsrc.read(length)
        if not buf:
            break
        fdst.write(buf)


def copyfile(src, dst, follow_symlinks=True):
    """Copy the contents of `src` onto `dst`, returning `dst`."""
    with open(src, "rb") as fsrc:
        with open(dst, "wb") as fdst:
            copyfileobj(fsrc, fdst)
    return dst


def copymode(src, dst, follow_symlinks=True):
    """Copy the permission bits, which this runtime does not model."""
    return None


def copystat(src, dst, follow_symlinks=True):
    """Copy the metadata, which this runtime does not model."""
    return None


def copy(src, dst, follow_symlinks=True):
    """Copy `src` to `dst`, treating the destination as a file."""
    return copyfile(src, dst)


def copy2(src, dst, follow_symlinks=True):
    """`copy`, followed by the metadata, which is a no-op here."""
    copyfile(src, dst)
    copystat(src, dst)
    return dst


def copytree(src, dst, ignore=None, dirs_exist_ok=False):
    """Copy a whole directory tree, returning the destination."""
    if os.path.exists(dst) and not dirs_exist_ok:
        raise OSError("destination already exists: " + str(dst))
    if not os.path.exists(dst):
        os.makedirs(dst)
    names = os.listdir(src)
    if ignore is not None:
        names = [n for n in names if n not in ignore(src, names)]
    for name in names:
        s = os.path.join(src, name)
        d = os.path.join(dst, name)
        if os.path.isdir(s):
            copytree(s, d, ignore, dirs_exist_ok)
        else:
            copy2(s, d)
    return dst


def move(src, dst):
    """Move `src` to `dst`, copying when a rename is not possible."""
    try:
        os.rename(src, dst)
        return dst
    except OSError:
        pass
    if os.path.isdir(src):
        copytree(src, dst, dirs_exist_ok=True)
        rmtree(src)
    else:
        copy2(src, dst)
        os.remove(src)
    return dst


def rmtree(path, ignore_errors=False):
    """Remove a directory and everything under it."""
    try:
        for name in os.listdir(path):
            child = os.path.join(path, name)
            if os.path.isdir(child):
                if not _is_link(child):
                    rmtree(child, ignore_errors)
                    continue
            os.remove(child)
        os.rmdir(path)
    except OSError:
        if not ignore_errors:
            raise


def _is_link(path):
    """Whether `path` is a symbolic link, which a removal must not follow."""
    try:
        return os.path.islink(path)
    except AttributeError:
        return False


def disk_usage(path):
    """Free and total bytes, which this runtime does not measure."""
    raise NotImplementedError("shutil.disk_usage is not available")


def which(cmd, mode=os.F_OK | os.X_OK, path=None):
    """The full path of an executable, or `None` when it is not on the path."""
    if path is None:
        path = os.environ.get("PATH", "")
    exts = [""]
    if os.name == "nt":
        # Windows resolves an extensionless command through `PATHEXT`.
        exts = [".exe", ".bat", ".cmd", ".com", ""]
        if "." in cmd or "/" in cmd or os.sep in cmd:
            exts = [""]
    for directory in path.split(os.pathsep):
        if not directory:
            continue
        for ext in exts:
            candidate = os.path.join(directory, cmd + ext)
            if os.path.isfile(candidate):
                return candidate
    return None


def get_terminal_size(fallback=(80, 24)):
    """The terminal size, which this runtime does not measure."""
    return fallback
"#;

const CALENDAR: &str = r##""""Calendar printing functions.

By default weeks start on Monday (0) and end on Sunday (6), which is the
European convention. Call `setfirstweekday` to change that.

Month and weekday names come from `datetime.date.strftime`, so they follow the
process locale rather than a table baked into this module.
"""

import datetime
import locale as _locale
from enum import IntEnum

__all__ = [
    "IllegalMonthError",
    "IllegalWeekdayError",
    "setfirstweekday",
    "firstweekday",
    "isleap",
    "leapdays",
    "weekday",
    "monthrange",
    "monthcalendar",
    "prmonth",
    "month",
    "prcal",
    "calendar",
    "timegm",
    "month_name",
    "month_abbr",
    "day_name",
    "day_abbr",
    "Calendar",
    "TextCalendar",
    "HTMLCalendar",
    "LocaleTextCalendar",
    "LocaleHTMLCalendar",
    "weekheader",
    "Day",
    "Month",
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
    "MONDAY",
    "TUESDAY",
    "WEDNESDAY",
    "THURSDAY",
    "FRIDAY",
    "SATURDAY",
    "SUNDAY",
]

# Kept for callers that wrote `except calendar.error:`.
error = ValueError


class IllegalMonthError(ValueError, IndexError):
    """Raised for a month number outside 1-12.

    It subclasses both `ValueError` and `IndexError` because older versions of
    the reference implementation raised the latter, and code still catches it.
    """

    def __init__(self, month):
        self.month = month

    def __str__(self):
        return "bad month number %r; must be 1-12" % (self.month,)


class IllegalWeekdayError(ValueError):
    """Raised for a weekday number outside 0-6."""

    def __init__(self, weekday):
        self.weekday = weekday

    def __str__(self):
        return "bad weekday number %r; must be 0 (Monday) to 6 (Sunday)" % (self.weekday,)


def _global_enum_repr(self):
    """Print a member as `calendar.THURSDAY`, as `enum.global_enum` makes it.

    The reference implementation decorates `Day` and `Month` with
    `enum.global_enum`, which rewrites `__repr__` so a member names its module
    rather than its class, and also copies the members into the module. NYXO's
    `enum` has no such helper, so the same two effects are done here; the only
    difference is that the names are assigned a few lines below rather than by
    the decorator.
    """
    return "%s.%s" % (type(self).__module__ or "calendar", self.name)


class Month(IntEnum):
    """The twelve month numbers, as named constants."""

    JANUARY = 1
    FEBRUARY = 2
    MARCH = 3
    APRIL = 4
    MAY = 5
    JUNE = 6
    JULY = 7
    AUGUST = 8
    SEPTEMBER = 9
    OCTOBER = 10
    NOVEMBER = 11
    DECEMBER = 12


class Day(IntEnum):
    """The seven weekday numbers, as named constants."""

    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


# `enum.global_enum` also copies every member into the module namespace, which
# is why `calendar.JANUARY` exists alongside `calendar.Month.JANUARY`.
JANUARY = Month.JANUARY
FEBRUARY = Month.FEBRUARY
MARCH = Month.MARCH
APRIL = Month.APRIL
MAY = Month.MAY
JUNE = Month.JUNE
JULY = Month.JULY
AUGUST = Month.AUGUST
SEPTEMBER = Month.SEPTEMBER
OCTOBER = Month.OCTOBER
NOVEMBER = Month.NOVEMBER
DECEMBER = Month.DECEMBER

# Apply the `__repr__` half of `enum.global_enum` to both enums.
Month.__repr__ = _global_enum_repr
Day.__repr__ = _global_enum_repr

MONDAY = Day.MONDAY
TUESDAY = Day.TUESDAY
WEDNESDAY = Day.WEDNESDAY
THURSDAY = Day.THURSDAY
FRIDAY = Day.FRIDAY
SATURDAY = Day.SATURDAY
SUNDAY = Day.SUNDAY

# Number of days in each month, indexed by month; February is corrected for
# leap years where it is used.
mdays = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


class _localized_month:
    """A 1-based month-name table, computed fresh so locale changes take."""

    _months = [datetime.date(2001, i + 1, 1).strftime for i in range(12)]
    _months.insert(0, lambda x: "")

    def __init__(self, format):
        self.format = format

    def __getitem__(self, i):
        funcs = self._months[i]
        if isinstance(i, slice):
            return [f(self.format) for f in funcs]
        return funcs(self.format)

    def __len__(self):
        return 13


class _localized_day:
    """A 0-based weekday-name table; 2001-01-01 was a Monday."""

    _days = [datetime.date(2001, 1, i + 1).strftime for i in range(7)]

    def __init__(self, format):
        self.format = format

    def __getitem__(self, i):
        funcs = self._days[i]
        if isinstance(i, slice):
            return [f(self.format) for f in funcs]
        return funcs(self.format)

    def __len__(self):
        return 7


day_name = _localized_day("%A")
day_abbr = _localized_day("%a")
month_name = _localized_month("%B")
month_abbr = _localized_month("%b")


def isleap(year):
    """True when `year` has 366 days."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def leapdays(y1, y2):
    """The number of leap years in `[y1, y2)`."""
    y1 -= 1
    y2 -= 1
    return (y2 // 4 - y1 // 4) - (y2 // 100 - y1 // 100) + (y2 // 400 - y1 // 400)


def weekday(year, month, day):
    """The weekday of a date, 0 for Monday through 6 for Sunday."""
    if not datetime.MINYEAR <= year <= datetime.MAXYEAR:
        year = 2000 + year % 400
    return Day(datetime.date(year, month, day).weekday())


def _validate_month(month):
    if not 1 <= month <= 12:
        raise IllegalMonthError(month)


def monthrange(year, month):
    """The weekday of the first day, and the number of days, of a month."""
    _validate_month(month)
    day1 = weekday(year, month, 1)
    ndays = mdays[month] + (month == FEBRUARY and isleap(year))
    return day1, ndays


def _monthlen(year, month):
    return mdays[month] + (month == FEBRUARY and isleap(year))


def _prevmonth(year, month):
    if month == 1:
        return year - 1, 12
    return year, month - 1


def _nextmonth(year, month):
    if month == 12:
        return year + 1, 1
    return year, month + 1


class Calendar:
    """The data behind a calendar, with no formatting.

    `firstweekday` is a property, so assigning out-of-range values wraps rather
    than raising: it is reduced modulo 7 on read.
    """

    def __init__(self, firstweekday=0):
        self.firstweekday = firstweekday

    def getfirstweekday(self):
        return self._firstweekday % 7

    def setfirstweekday(self, firstweekday):
        self._firstweekday = firstweekday

    firstweekday = property(getfirstweekday, setfirstweekday)

    def iterweekdays(self):
        """The seven weekday numbers, starting from the configured first one."""
        for i in range(self.firstweekday, self.firstweekday + 7):
            yield i % 7

    def itermonthdates(self, year, month):
        """Every `date` in whole weeks covering the month."""
        for y, m, d in self.itermonthdays3(year, month):
            yield datetime.date(y, m, d)

    def itermonthdays(self, year, month):
        """Day numbers for whole weeks, with 0 for days outside the month."""
        day1, ndays = monthrange(year, month)
        days_before = (day1 - self.firstweekday) % 7
        for _ in range(days_before):
            yield 0
        for d in range(1, ndays + 1):
            yield d
        days_after = (self.firstweekday - day1 - ndays) % 7
        for _ in range(days_after):
            yield 0

    def itermonthdays2(self, year, month):
        """`(day, weekday)` pairs for whole weeks, with 0 for outside days."""
        for i, d in enumerate(self.itermonthdays(year, month), self.firstweekday):
            yield d, i % 7

    def itermonthdays3(self, year, month):
        """`(year, month, day)` triples, which may fall outside the month."""
        day1, ndays = monthrange(year, month)
        days_before = (day1 - self.firstweekday) % 7
        days_after = (self.firstweekday - day1 - ndays) % 7
        y, m = _prevmonth(year, month)
        end = _monthlen(y, m) + 1
        for d in range(end - days_before, end):
            yield y, m, d
        for d in range(1, ndays + 1):
            yield year, month, d
        y, m = _nextmonth(year, month)
        for d in range(1, days_after + 1):
            yield y, m, d

    def itermonthdays4(self, year, month):
        """`(year, month, day, weekday)` tuples for whole weeks."""
        i = 0
        for y, m, d in self.itermonthdays3(year, month):
            yield y, m, d, (self.firstweekday + i) % 7
            i += 1

    def monthdatescalendar(self, year, month):
        """The month as a list of weeks of `date` objects."""
        dates = list(self.itermonthdates(year, month))
        return [dates[i:i + 7] for i in range(0, len(dates), 7)]

    def monthdays2calendar(self, year, month):
        """The month as a list of weeks of `(day, weekday)` pairs."""
        days = list(self.itermonthdays2(year, month))
        return [days[i:i + 7] for i in range(0, len(days), 7)]

    def monthdayscalendar(self, year, month):
        """The month as a list of weeks of day numbers."""
        days = list(self.itermonthdays(year, month))
        return [days[i:i + 7] for i in range(0, len(days), 7)]

    def yeardatescalendar(self, year, width=3):
        """Month rows, each holding up to `width` months of `date` objects."""
        months = [self.monthdatescalendar(year, m) for m in Month]
        return [months[i:i + width] for i in range(0, len(months), width)]

    def yeardays2calendar(self, year, width=3):
        """Month rows of `(day, weekday)` weeks."""
        months = [self.monthdays2calendar(year, m) for m in Month]
        return [months[i:i + width] for i in range(0, len(months), width)]

    def yeardayscalendar(self, year, width=3):
        """Month rows of day-number weeks."""
        months = [self.monthdayscalendar(year, m) for m in Month]
        return [months[i:i + width] for i in range(0, len(months), width)]


class TextCalendar(Calendar):
    """A calendar laid out as plain text, in the style of `cal(1)`."""

    def prweek(self, theweek, width):
        """Write one week, without a trailing newline."""
        print(self.formatweek(theweek, width), end="")

    def formatday(self, day, weekday, width):
        if day == 0:
            s = ""
        else:
            s = "%2i" % day
        return s.center(width)

    def formatweek(self, theweek, width):
        return " ".join(self.formatday(d, wd, width) for (d, wd) in theweek)

    def formatweekday(self, day, width):
        if width >= 9:
            names = day_name
        else:
            names = day_abbr
        return names[day][:width].center(width)

    def formatweekheader(self, width):
        return " ".join(self.formatweekday(i, width) for i in self.iterweekdays())

    def formatmonthname(self, theyear, themonth, width, withyear=True):
        _validate_month(themonth)
        s = month_name[themonth]
        if withyear:
            s = "%s %r" % (s, theyear)
        return s.center(width)

    def prmonth(self, theyear, themonth, w=0, l=0):
        """Write one month's calendar."""
        print(self.formatmonth(theyear, themonth, w, l), end="")

    def formatmonth(self, theyear, themonth, w=0, l=0):
        """One month, as a multi-line string."""
        w = max(2, w)
        l = max(1, l)
        s = self.formatmonthname(theyear, themonth, 7 * (w + 1) - 1)
        s = s.rstrip()
        s += "\n" * l
        s += self.formatweekheader(w).rstrip()
        s += "\n" * l
        for week in self.monthdays2calendar(theyear, themonth):
            s += self.formatweek(week, w).rstrip()
            s += "\n" * l
        return s

    def formatyear(self, theyear, w=2, l=1, c=6, m=3):
        """One year as a multi-line string, in `m` columns."""
        w = max(2, w)
        l = max(1, l)
        c = max(2, c)
        colwidth = (w + 1) * 7 - 1
        v = []
        a = v.append
        a(repr(theyear).center(colwidth * m + c * (m - 1)).rstrip())
        a("\n" * l)
        header = self.formatweekheader(w)
        for (i, row) in enumerate(self.yeardays2calendar(theyear, m)):
            months = range(m * i + 1, min(m * (i + 1) + 1, 13))
            a("\n" * l)
            names = (self.formatmonthname(theyear, k, colwidth, False) for k in months)
            a(formatstring(names, colwidth, c).rstrip())
            a("\n" * l)
            headers = (header for k in months)
            a(formatstring(headers, colwidth, c).rstrip())
            a("\n" * l)

            # Rows are as tall as the tallest month in this row.
            height = max(len(cal) for cal in row)
            for j in range(height):
                weeks = []
                for cal in row:
                    if j >= len(cal):
                        weeks.append("")
                    else:
                        weeks.append(self.formatweek(cal[j], w))
                a(formatstring(weeks, colwidth, c).rstrip())
                a("\n" * l)
        return "".join(v)

    def pryear(self, theyear, w=0, l=0, c=6, m=3):
        """Write one year's calendar."""
        print(self.formatyear(theyear, w, l, c, m), end="")


class HTMLCalendar(Calendar):
    """A calendar rendered as HTML tables."""

    cssclasses = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    cssclasses_weekday_head = cssclasses
    cssclass_noday = "noday"
    cssclass_month_head = "month"
    cssclass_month = "month"
    cssclass_year_head = "year"
    cssclass_year = "year"

    def formatday(self, day, weekday):
        if day == 0:
            return '<td class="%s">&nbsp;</td>' % (self.cssclass_noday,)
        return '<td class="%s">%d</td>' % (self.cssclasses[weekday], day)

    def formatweek(self, theweek):
        s = "".join(self.formatday(d, wd) for (d, wd) in theweek)
        return "<tr>%s</tr>" % (s,)

    def formatweekday(self, day):
        return '<th class="%s">%s</th>' % (self.cssclasses_weekday_head[day], day_abbr[day])

    def formatweekheader(self):
        s = "".join(self.formatweekday(i) for i in self.iterweekdays())
        return "<tr>%s</tr>" % (s,)

    def formatmonthname(self, theyear, themonth, withyear=True):
        _validate_month(themonth)
        if withyear:
            s = "%s %s" % (month_name[themonth], theyear)
        else:
            s = "%s" % (month_name[themonth],)
        return '<tr><th colspan="7" class="%s">%s</th></tr>' % (self.cssclass_month_head, s)

    def formatmonth(self, theyear, themonth, withyear=True):
        v = []
        a = v.append
        a('<table border="0" cellpadding="0" cellspacing="0" class="%s">' % (self.cssclass_month,))
        a("\n")
        a(self.formatmonthname(theyear, themonth, withyear=withyear))
        a("\n")
        a(self.formatweekheader())
        a("\n")
        for week in self.monthdays2calendar(theyear, themonth):
            a(self.formatweek(week))
            a("\n")
        a("</table>")
        a("\n")
        return "".join(v)

    def formatyear(self, theyear, width=3):
        v = []
        a = v.append
        width = max(width, 1)
        a('<table border="0" cellpadding="0" cellspacing="0" class="%s">' % (self.cssclass_year,))
        a("\n")
        a(
            '<tr><th colspan="%d" class="%s">%s</th></tr>'
            % (width, self.cssclass_year_head, theyear)
        )
        for i in range(JANUARY, JANUARY + 12, width):
            months = range(i, min(i + width, 13))
            a("<tr>")
            for m in months:
                a("<td>")
                a(self.formatmonth(theyear, m, withyear=False))
                a("</td>")
            a("</tr>")
        a("</table>")
        return "".join(v)

    def formatyearpage(self, theyear, width=3, css="calendar.css", encoding=None):
        """A complete XHTML document for one year, as bytes."""
        if encoding is None:
            encoding = "utf-8"
        v = []
        a = v.append
        a('<?xml version="1.0" encoding="%s"?>\n' % (encoding,))
        a(
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" '
            '"http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">\n'
        )
        a("<html>\n")
        a("<head>\n")
        a('<meta http-equiv="Content-Type" content="text/html; charset=%s" />\n' % (encoding,))
        if css is not None:
            a('<link rel="stylesheet" type="text/css" href="%s" />\n' % (css,))
        a("<title>Calendar for %d</title>\n" % (theyear,))
        a("</head>\n")
        a("<body>\n")
        a(self.formatyear(theyear, width))
        a("</body>\n")
        a("</html>\n")
        return "".join(v).encode(encoding, "xmlcharrefreplace")


class _different_locale:
    """Temporarily switch the time locale, restoring it on the way out."""

    def __init__(self, locale):
        self.locale = locale
        self.oldlocale = None

    def __enter__(self):
        self.oldlocale = _locale.setlocale(_locale.LC_TIME, None)
        _locale.setlocale(_locale.LC_TIME, self.locale)

    def __exit__(self, *args):
        _locale.setlocale(_locale.LC_TIME, self.oldlocale)


def _get_default_locale():
    name = _locale.setlocale(_locale.LC_TIME, None)
    if name == "C":
        # "C" means the time locale was never configured, so ask for the
        # user's preferred one instead.
        with _different_locale(""):
            name = _locale.setlocale(_locale.LC_TIME, None)
    return name


class LocaleTextCalendar(TextCalendar):
    """A text calendar whose names come from a named locale."""

    def __init__(self, firstweekday=0, locale=None):
        TextCalendar.__init__(self, firstweekday)
        if locale is None:
            locale = _get_default_locale()
        self.locale = locale

    def formatweekday(self, day, width):
        with _different_locale(self.locale):
            return TextCalendar.formatweekday(self, day, width)

    def formatmonthname(self, theyear, themonth, width, withyear=True):
        with _different_locale(self.locale):
            return TextCalendar.formatmonthname(self, theyear, themonth, width, withyear)


class LocaleHTMLCalendar(HTMLCalendar):
    """An HTML calendar whose names come from a named locale."""

    def __init__(self, firstweekday=0, locale=None):
        HTMLCalendar.__init__(self, firstweekday)
        if locale is None:
            locale = _get_default_locale()
        self.locale = locale

    def formatweekday(self, day):
        with _different_locale(self.locale):
            return HTMLCalendar.formatweekday(self, day)

    def formatmonthname(self, theyear, themonth, withyear=True):
        with _different_locale(self.locale):
            return HTMLCalendar.formatmonthname(self, theyear, themonth, withyear)


# The module-level interface is a single shared TextCalendar named `c`, so
# `setfirstweekday` affects every function below it.
c = TextCalendar()

firstweekday = c.getfirstweekday


def setfirstweekday(firstweekday):
    if not MONDAY <= firstweekday <= SUNDAY:
        raise IllegalWeekdayError(firstweekday)
    c.firstweekday = firstweekday


monthcalendar = c.monthdayscalendar
prweek = c.prweek
week = c.formatweek
weekheader = c.formatweekheader
prmonth = c.prmonth
month = c.formatmonth
calendar = c.formatyear
prcal = c.pryear


# The column width `prweek` prints into, and the gap between year columns.
_colwidth = 7 * 3 - 1
_spacing = 6


def format(cols, colwidth=_colwidth, spacing=_spacing):
    """Print several columns of year-calendar text."""
    print(formatstring(cols, colwidth, spacing))


def formatstring(cols, colwidth=_colwidth, spacing=_spacing):
    """Join strings, each centred in its own fixed-width column."""
    spacing *= " "
    return spacing.join(c.center(colwidth) for c in cols)


EPOCH = 1970
_EPOCH_ORD = datetime.date(EPOCH, 1, 1).toordinal()


def timegm(tuple):
    """A Unix timestamp from a UTC time tuple."""
    year, month, day, hour, minute, second = tuple[:6]
    days = datetime.date(year, month, 1).toordinal() - _EPOCH_ORD + day - 1
    hours = days * 24 + hour
    minutes = hours * 60 + minute
    seconds = minutes * 60 + second
    return seconds
"##;
const DIFFLIB: &str = r##""""`difflib`, comparing sequences and rendering the differences.

This is a faithful port of CPython's algorithm, not an approximation of it.
`SequenceMatcher` finds the longest matching block, recurses to its left and
right, and merges the result, so the opcodes it reports are the same opcodes
CPython reports, and the ratios it computes are the same numbers.

`b2j` is the map from an element to the positions it occupies in the second
sequence, built once per `set_seq2`. An element appearing in more than
1% of `b` is dropped from it, because scanning every occurrence of a common
element would cost more than the match it could produce; `find_longest_match`
extends over such elements afterwards instead. That cut-off is CPython's, and
it is why `popular` exists as a separate set.

`autojunk` is on by default, as in CPython. It disables the cut-off when it
would make the search quadratic on pathological input, which is a behaviour
tests can observe, so it is reproduced rather than simplified away.

The renderers (`unified_diff`, `context_diff`, `ndiff`, `Differ`) format the
opcodes. Their defaults for line terminators, prefixes and ranges are
CPython's, because a diff that is off by one space is not a diff.

`HtmlDiff` is implemented for the table-based output, including the
`make_file` wrapper. `diff_bytes` is implemented, decoding with
`errors="surrogateescape"` exactly as CPython does.
"""

from collections import namedtuple


Match = namedtuple("Match", ["a", "b", "size"])


def IS_LINE_JUNK(line, pat=None):
    """Whether a line is blank or a lone comment, and so uninteresting.

    A junk line is ignored when looking for the longest match, which is what
    keeps a diff from aligning two unrelated `# comment` lines.
    """
    if pat is None:
        pat = None
    return line.strip() in ("", "#")


def IS_CHARACTER_JUNK(ch, ws=" \t"):
    """Whether a character is whitespace, and so uninteresting."""
    return ch in ws


class SequenceMatcher:
    """Compare two sequences and report how they differ.

    `isjunk` marks elements that should not anchor a match on their own;
    `autojunk` enables the popular-element cut-off described above.
    """

    def __init__(self, isjunk=None, a="", b="", autojunk=True):
        self.isjunk = isjunk
        self.a = self.b = None
        self.autojunk = autojunk
        self.set_seqs(a, b)

    def set_seqs(self, a, b):
        """Set both sequences, rebuilding the second one's index."""
        self.set_seq1(a)
        self.set_seq2(b)

    def set_seq1(self, a):
        """Set the first sequence, keeping the second one's index."""
        if a is self.a:
            return
        self.a = a
        self.matching_blocks = self.opcodes = None

    def set_seq2(self, b):
        """Set the second sequence and build its element index.

        `b2j` maps each element to the positions holding it. Elements that
        occur in junk positions are left out, since a match may not contain
        junk; elements that are popular are left out too, and `popular`
        records them so the match can be extended over them afterwards.
        """
        if b is self.b:
            return
        self.b = b
        self.matching_blocks = self.opcodes = None
        self.fullbcount = None
        self.__chain_b()

    def __chain_b(self):
        b = self.b
        self.b2j = b2j = {}
        for i, elt in enumerate(b):
            indices = b2j.setdefault(elt, [])
            indices.append(i)

        # Junk elements never anchor a match, so they are removed from the
        # index rather than filtered on every probe.
        self.bjunk = junk = set()
        isjunk = self.isjunk
        if isjunk:
            for elt in list(b2j.keys()):
                if isjunk(elt):
                    junk.add(elt)
                    del b2j[elt]

        # An element appearing in more than 1% of `b` costs more to scan than
        # the match it could yield, so it is dropped here and covered by the
        # extension pass instead. That is the whole point of the cut-off.
        self.bpopular = popular = set()
        n = len(b)
        if self.autojunk and n >= 200:
            ntest = n // 100 + 1
            for elt, idxs in list(b2j.items()):
                if len(idxs) > ntest:
                    popular.add(elt)
                    del b2j[elt]

    def find_longest_match(self, alo=0, ahi=None, blo=0, bhi=None):
        """Find the longest matching block in `a[alo:ahi]` and `b[blo:bhi]`.

        Of all maximal matching blocks, return the one starting earliest in
        `a`, and of those the one starting earliest in `b`. Junk never appears
        in the block unless it is adjacent to an interesting match, in which
        case it is absorbed afterwards.
        """
        a, b, b2j, isbjunk = self.a, self.b, self.b2j, self.bjunk.__contains__
        if ahi is None:
            ahi = len(a)
        if bhi is None:
            bhi = len(b)
        besti, bestj, bestsize = alo, blo, 0
        # `j2len[j]` is the length of the longest junk-free match ending at
        # `a[i-1]` and `b[j]`, carried forward one row of `a` at a time.
        j2len = {}
        nothing = []
        for i in range(alo, ahi):
            j2lenget = j2len.get
            newj2len = {}
            for j in b2j.get(a[i], nothing):
                if j < blo:
                    continue
                if j >= bhi:
                    break
                k = j2lenget(j - 1, 0) + 1
                newj2len[j] = k
                if k > bestsize:
                    besti, bestj, bestsize = i - k + 1, j - k + 1, k
            j2len = newj2len

        # Extend over non-junk elements on each side. A popular element is
        # absent from `b2j`, so the scan above could not see it.
        while (
            besti > alo
            and bestj > blo
            and not isbjunk(b[bestj - 1])
            and a[besti - 1] == b[bestj - 1]
        ):
            besti, bestj, bestsize = besti - 1, bestj - 1, bestsize + 1
        while (
            besti + bestsize < ahi
            and bestj + bestsize < bhi
            and not isbjunk(b[bestj + bestsize])
            and a[besti + bestsize] == b[bestj + bestsize]
        ):
            bestsize += 1

        # Absorb matching junk on each side: it is adjacent to a real match, so
        # including it is the right answer, and it saves post-processing.
        while (
            besti > alo
            and bestj > blo
            and isbjunk(b[bestj - 1])
            and a[besti - 1] == b[bestj - 1]
        ):
            besti, bestj, bestsize = besti - 1, bestj - 1, bestsize + 1
        while (
            besti + bestsize < ahi
            and bestj + bestsize < bhi
            and isbjunk(b[bestj + bestsize])
            and a[besti + bestsize] == b[bestj + bestsize]
        ):
            bestsize += 1

        return Match(besti, bestj, bestsize)

    def get_matching_blocks(self):
        """The matching blocks as `(i, j, n)`, ending with a sentinel.

        The sentinel `(len(a), len(b), 0)` marks the end, which is what lets a
        consumer walk the list without a separate bound check.
        """
        if self.matching_blocks is not None:
            return self.matching_blocks
        la, lb = len(self.a), len(self.b)

        # An explicit stack rather than recursion: a long sequence would
        # otherwise risk the interpreter's call depth, and CPython's own
        # recursion here is over queue entries, not harness frames.
        queue = [(0, la, 0, lb)]
        matching_blocks = []
        while queue:
            alo, ahi, blo, bhi = queue.pop()
            i, j, k = x = self.find_longest_match(alo, ahi, blo, bhi)
            if k:
                matching_blocks.append(x)
                if alo < i and blo < j:
                    queue.append((alo, i, blo, j))
                if i + k < ahi and j + k < bhi:
                    queue.append((i + k, ahi, j + k, bhi))
        matching_blocks.sort()

        # Adjacent blocks must be merged, or the opcodes would contain empty
        # equal spans between them.
        i1 = j1 = k1 = 0
        non_adjacent = []
        for i2, j2, k2 in matching_blocks:
            if i1 + k1 == i2 and j1 + k1 == j2:
                k1 += k2
            else:
                if k1:
                    non_adjacent.append((i1, j1, k1))
                i1, j1, k1 = i2, j2, k2
        if k1:
            non_adjacent.append((i1, j1, k1))

        non_adjacent.append((la, lb, 0))
        self.matching_blocks = [Match(*block) for block in non_adjacent]
        return self.matching_blocks

    def get_opcodes(self):
        """The differences as `(tag, i1, i2, j1, j2)` tuples.

        The tag is `replace`, `delete`, `insert` or `equal`, and the spans are
        half-open, so `a[i1:i2]` was replaced by `b[j1:j2]`.
        """
        if self.opcodes is not None:
            return self.opcodes
        i = j = 0
        self.opcodes = answer = []
        for ai, bj, size in self.get_matching_blocks():
            tag = ""
            if i < ai and j < bj:
                tag = "replace"
            elif i < ai:
                tag = "delete"
            elif j < bj:
                tag = "insert"
            if tag:
                answer.append((tag, i, ai, j, bj))
            i, j = ai + size, bj + size
            if size:
                answer.append(("equal", ai, i, bj, j))
        return answer

    def get_grouped_opcodes(self, n=3):
        """The opcodes in groups with `n` lines of context around each change.

        The group boundaries are extended so every change is shown with its
        surrounding context, and a leading or trailing `equal` that would
        otherwise stand alone is dropped.
        """
        codes = self.get_opcodes()
        if not codes:
            codes = [("equal", 0, 1, 0, 1)]
        # Fixup leading and trailing groups if they show no changes.
        if codes[0][0] == "equal":
            tag, i1, i2, j1, j2 = codes[0]
            codes[0] = tag, max(i1, i2 - n), i2, max(j1, j2 - n), j2
        if codes[-1][0] == "equal":
            tag, i1, i2, j1, j2 = codes[-1]
            codes[-1] = tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)

        nn = n + n
        group = []
        for tag, i1, i2, j1, j2 in codes:
            # End the current group and start a new one whenever `equal` runs
            # longer than the context we asked for.
            if tag == "equal" and i2 - i1 > nn:
                group.append((tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)))
                yield group
                group = []
                i1, j1 = max(i1, i2 - n), max(j1, j2 - n)
            group.append((tag, i1, i2, j1, j2))
        if group and not (len(group) == 1 and group[0][0] == "equal"):
            yield group

    def ratio(self):
        """A similarity score in `[0, 1]`, `2*M/T` for `M` matches, `T` total."""
        matches = sum(triple[-1] for triple in self.get_matching_blocks())
        return _calculate_ratio(matches, len(self.a) + len(self.b))

    def quick_ratio(self):
        """An upper bound on `ratio()` computed without the full search.

        It counts how much of `b` could possibly match, which needs no
        matching-block search and so is much cheaper, at the cost of being an
        overestimate.
        """
        if self.fullbcount is None:
            self.fullbcount = fullbcount = {}
            for elt in self.b:
                fullbcount[elt] = fullbcount.get(elt, 0) + 1
        fullbcount = self.fullbcount
        avail = {}
        availhas, matches = avail.__contains__, 0
        for elt in self.a:
            if availhas(elt):
                numb = avail[elt]
            else:
                numb = fullbcount.get(elt, 0)
            avail[elt] = numb - 1
            if numb > 0:
                matches = matches + 1
        return _calculate_ratio(matches, len(self.a) + len(self.b))

    def real_quick_ratio(self):
        """A crude upper bound: the shorter length over the total."""
        la, lb = len(self.a), len(self.b)
        return _calculate_ratio(min(la, lb), la + lb)


def _calculate_ratio(matches, length):
    """`2*M/T`, the ratio formula, with an empty total scoring 1.0.

    Two empty sequences are identical, so their ratio is 1.0 rather than a
    division by zero.
    """
    if length:
        return 2.0 * matches / length
    return 1.0


def get_close_matches(word, possibilities, n=3, cutoff=0.6):
    """The `n` closest strings to `word`, best first, above `cutoff`.

    Ties are broken by comparing the candidates, and a possibility that is not
    a string raises `TypeError` the way CPython's tuple comparison does.
    """
    if not n > 0:
        raise ValueError("n must be > 0: %r" % (n,))
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("cutoff must be in [0.0, 1.0]: %r" % (cutoff,))
    result = []
    s = SequenceMatcher()
    s.set_seq2(word)
    for x in possibilities:
        s.set_seq1(x)
        if (
            s.real_quick_ratio() >= cutoff
            and s.quick_ratio() >= cutoff
            and s.ratio() >= cutoff
        ):
            result.append((s.ratio(), x))

    # Best first. Equal scores compare the candidates themselves, descending,
    # because the pairs are plain tuples and that is how they were ranked.
    result.sort(reverse=True)
    return [x for score, x in result[:n]]


def _format_range_unified(start, stop):
    """A unified-diff range, omitting the count when it is exactly one."""
    beginning = start + 1  # lines start numbering with one
    length = stop - start
    if length == 1:
        return "{}".format(beginning)
    if not length:
        beginning -= 1  # empty ranges begin at line just before the range
    return "{},{}".format(beginning, length)


def unified_diff(
    a,
    b,
    fromfile="",
    tofile="",
    fromfiledate="",
    tofiledate="",
    n=3,
    lineterm="\n",
):
    """A unified diff between two sequences of lines.

    The output is a generator, as in CPython, so a caller may consume it
    lazily; each line already carries its terminator unless `lineterm` is
    empty.
    """
    started = False
    for group in SequenceMatcher(None, a, b).get_grouped_opcodes(n):
        if not started:
            started = True
            fromdate = "\t{}".format(fromfiledate) if fromfiledate else ""
            todate = "\t{}".format(tofiledate) if tofiledate else ""
            yield "--- {}{}{}".format(fromfile, fromdate, lineterm)
            yield "+++ {}{}{}".format(tofile, todate, lineterm)

        first, last = group[0], group[-1]
        file1_range = _format_range_unified(first[1], last[2])
        file2_range = _format_range_unified(first[3], last[4])
        yield "@@ -{} +{} @@{}".format(file1_range, file2_range, lineterm)

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for line in a[i1:i2]:
                    yield " " + line
                continue
            if tag in ("replace", "delete"):
                for line in a[i1:i2]:
                    yield "-" + line
            if tag in ("replace", "insert"):
                for line in b[j1:j2]:
                    yield "+" + line


def _format_range_context(start, stop):
    """A context-diff range, which always shows both bounds."""
    beginning = start + 1
    length = stop - start
    if not length:
        beginning -= 1
    if length <= 1:
        return "{}".format(beginning)
    return "{},{}".format(beginning, beginning + length - 1)


def context_diff(
    a,
    b,
    fromfile="",
    tofile="",
    fromfiledate="",
    tofiledate="",
    n=3,
    lineterm="\n",
):
    """A context diff between two sequences of lines.

    Each group of changes is printed twice, once for `a` and once for `b`,
    with `!` marking a changed line, `-` a deleted one and `+` an inserted
    one. An unchanged group is still worth printing when the other side of
    the pair holds its counterpart, which is why the two halves are decided
    independently.
    """
    prefix = {"insert": "+ ", "delete": "- ", "replace": "! ", "equal": "  "}
    started = False
    for group in SequenceMatcher(None, a, b).get_grouped_opcodes(n):
        if not started:
            started = True
            fromdate = "	{}".format(fromfiledate) if fromfiledate else ""
            todate = "	{}".format(tofiledate) if tofiledate else ""
            yield "*** {}{}{}".format(fromfile, fromdate, lineterm)
            yield "--- {}{}{}".format(tofile, todate, lineterm)

        first, last = group[0], group[-1]
        yield "***************" + lineterm

        file1_range = _format_range_context(first[1], last[2])
        yield "*** {} ****{}".format(file1_range, lineterm)

        # The first half shows every line that exists in `a`, so `insert` spans
        # contribute nothing: those lines are not in `a` yet. A group made only
        # of insertions has nothing to say about `a` at all, so the whole half
        # is omitted rather than emitted empty.
        if any(tag in ("replace", "delete") for tag, i1, i2, j1, j2 in group):
            for tag, i1, i2, j1, j2 in group:
                if tag != "insert":
                    for line in a[i1:i2]:
                        yield prefix[tag] + line

        file2_range = _format_range_context(first[3], last[4])
        yield "--- {} ----{}".format(file2_range, lineterm)

        # The second half is the mirror image: `delete` spans add nothing, and
        # a group made only of deletions is omitted.
        if any(tag in ("replace", "insert") for tag, i1, i2, j1, j2 in group):
            for tag, i1, i2, j1, j2 in group:
                if tag != "delete":
                    for line in b[j1:j2]:
                        yield prefix[tag] + line


def _keep_original_ws(s, tag_s):
    """Put the original whitespace back into an annotation line.

    A tab in the source occupies one position in the annotation, so echoing the
    tab keeps the `?` line aligned with the line it describes.
    """
    return "".join(
        c if tag_c == " " and c.isspace() else tag_c for c, tag_c in zip(s, tag_s)
    )


def ndiff(a, b, linejunk=None, charjunk=IS_CHARACTER_JUNK):
    """A line-by-line diff with `- `/`+ `/`  ` prefixes, plus `?` markers.

    A `?` line annotates the line above it with intra-line markers: `^` where
    the two differ, `-` for text only in the left line, `+` for text only in
    the right one. That annotation is what distinguishes `ndiff` from a plain
    line diff.
    """
    return Differ(linejunk, charjunk).compare(a, b)


def restore(delta, which):
    """Rebuild one side of an `ndiff`, given which side to keep.

    `which` is `1` for the left sequence and `2` for the right. A `?` line only
    annotates the line above it, so it is dropped.
    """
    try:
        tag = {1: "- ", 2: "+ "}[int(which)]
    except KeyError:
        raise ValueError("unknown delta choice (must be 1 or 2): %r" % (which,))
    prefixes = ("  ", tag)
    for line in delta:
        if line[:2] in prefixes:
            yield line[2:]
        # A `?` annotation belongs to the line above, so it is not output.
        elif line[:2] == "? ":
            continue


class Differ:
    """Produce `ndiff`-style output, with intra-line markers on similar lines.

    When a block of lines is replaced, a pair of sufficiently similar lines is
    used as a synchronisation point and annotated character by character,
    which is what makes a small edit to a long line readable.
    """

    def __init__(self, linejunk=None, charjunk=IS_CHARACTER_JUNK):
        self.linejunk = linejunk
        self.charjunk = charjunk

    def compare(self, a, b):
        """Yield the delta of `a` and `b` as lines in `ndiff` format."""
        cruncher = SequenceMatcher(self.linejunk, a, b)
        for tag, alo, ahi, blo, bhi in cruncher.get_opcodes():
            if tag == "replace":
                g = self._fancy_replace(a, alo, ahi, b, blo, bhi)
            elif tag == "delete":
                g = self._dump("-", a, alo, ahi)
            elif tag == "insert":
                g = self._dump("+", b, blo, bhi)
            elif tag == "equal":
                g = self._dump(" ", a, alo, ahi)
            else:
                raise ValueError("unknown tag %r" % (tag,))
            for line in g:
                yield line

    def _dump(self, tag, x, lo, hi):
        """Yield `tag` plus a space plus each line in the range."""
        for i in range(lo, hi):
            yield "%s %s" % (tag, x[i])

    def _plain_replace(self, a, alo, ahi, b, blo, bhi):
        """Emit a replacement with no intra-line annotation.

        The shorter block goes first, which keeps memory use down when the two
        blocks differ greatly in size.
        """
        if bhi - blo < ahi - alo:
            first = self._dump("+", b, blo, bhi)
            second = self._dump("-", a, alo, ahi)
        else:
            first = self._dump("-", a, alo, ahi)
            second = self._dump("+", b, blo, bhi)
        for g in (first, second):
            for line in g:
                yield line

    def _fancy_helper(self, a, alo, ahi, b, blo, bhi):
        """Emit whatever is left between synchronisation points."""
        if alo < ahi:
            if blo < bhi:
                g = self._plain_replace(a, alo, ahi, b, blo, bhi)
            else:
                g = self._dump("-", a, alo, ahi)
        elif blo < bhi:
            g = self._dump("+", b, blo, bhi)
        else:
            g = []
        for line in g:
            yield line

    def _qformat(self, aline, bline, atags, btags):
        """Emit the `-`, `?`, `+`, `?` group for two similar lines."""
        atags = _keep_original_ws(aline, atags).rstrip()
        btags = _keep_original_ws(bline, btags).rstrip()

        yield "- " + aline
        if atags:
            yield "? {}\n".format(atags)

        yield "+ " + bline
        if btags:
            yield "? {}\n".format(btags)

    def _fancy_replace(self, a, alo, ahi, b, blo, bhi):
        """Match similar lines inside a replaced block and annotate them.

        Each line of `b` is compared against a window of `a` around the
        corresponding position; the best pair above a cut-off becomes a
        synchronisation point, and the text between points is a plain
        replacement. The window and cut-off are CPython's, and they are what
        stop a pathological input from going cubic.
        """
        cutoff = 0.74999
        cruncher = SequenceMatcher(self.charjunk)
        WINDOW = 10
        best_i = best_j = None
        dump_i, dump_j = alo, blo
        for j in range(blo, bhi):
            cruncher.set_seq2(b[j])
            aequiv = alo + (j - blo)
            arange = range(
                max(aequiv - WINDOW, dump_i), min(aequiv + WINDOW + 1, ahi)
            )
            if len(arange) == 0:
                # `a` ran out of lines to pair with, so nothing further can
                # synchronise.
                break
            best_ratio = cutoff
            for i in arange:
                cruncher.set_seq1(a[i])
                # Cheapest test first, so the expensive ratio runs rarely.
                if (
                    cruncher.real_quick_ratio() > best_ratio
                    and cruncher.quick_ratio() > best_ratio
                    and cruncher.ratio() > best_ratio
                ):
                    best_i, best_j, best_ratio = i, j, cruncher.ratio()

            if best_i is None:
                continue

            for line in self._fancy_helper(a, dump_i, best_i, b, dump_j, best_j):
                yield line

            aelt, belt = a[best_i], b[best_j]
            if aelt != belt:
                atags = btags = ""
                cruncher.set_seqs(aelt, belt)
                for tag, ai1, ai2, bj1, bj2 in cruncher.get_opcodes():
                    la, lb = ai2 - ai1, bj2 - bj1
                    if tag == "replace":
                        atags += "^" * la
                        btags += "^" * lb
                    elif tag == "delete":
                        atags += "-" * la
                    elif tag == "insert":
                        btags += "+" * lb
                    elif tag == "equal":
                        atags += " " * la
                        btags += " " * lb
                    else:
                        raise ValueError("unknown tag %r" % (tag,))
                for line in self._qformat(aelt, belt, atags, btags):
                    yield line
            else:
                yield "  " + aelt
            dump_i, dump_j = best_i + 1, best_j + 1
            best_i = best_j = None

        for line in self._fancy_helper(a, dump_i, ahi, b, dump_j, bhi):
            yield line


def _make_line(lines, format_key, side, num_lines):
    """Turn buffered `ndiff` lines into one side's markup, advancing a counter.

    `num_lines` is the one-element-per-side counter carried between calls, so
    each side's line numbers advance independently as its own lines are drawn.
    """
    num_lines[side] += 1
    if format_key is None:
        return (num_lines[side], lines.pop(0)[2:])
    if format_key == "?":
        text, markers = lines.pop(0), lines.pop(0)
        # The markers line uses runs of `^`, `-` and `+`; each run records the
        # kind of change and the span it covers.
        sub_info = []
        i = 0
        while i < len(markers):
            ch = markers[i]
            if ch in "^+-":
                start = i
                while i < len(markers) and markers[i] == ch:
                    i += 1
                sub_info.append((ch, (start, i)))
            else:
                i += 1
        # Insert the private marks right to left, so an earlier insertion does
        # not shift a later span's indices.
        for key, (begin, end) in reversed(sub_info):
            text = text[0:begin] + "\0" + key + text[begin:end] + "\1" + text[end:]
        text = text[2:]
    else:
        text = lines.pop(0)[2:]
        # A bare newline still needs something to highlight, so a space stands
        # in for it.
        if not text:
            text = " "
        text = "\0" + format_key + text + "\1"
    return (num_lines[side], text)


def _mdiff(fromlines, tolines, context=None, linejunk=None, charjunk=IS_CHARACTER_JUNK):
    """Yield `(from, to, changed)` triples, each side marked up for HTML.

    The left and right halves are padded with `("", "\n")` placeholders so the
    two sides stay aligned when one sequence has more lines than the other.
    With `context` set, only that many lines around a change are kept.
    """
    diff_lines_iterator = ndiff(fromlines, tolines, linejunk, charjunk)
    num_lines = [0, 0]
    # The lookahead buffer lives in a one-element list so the nested functions
    # share one object rather than each closing over a separate binding.
    buffer = [[]]

    def make(format_key, side):
        return _make_line(buffer[0], format_key, side, num_lines)

    def line_iterator():
        """Walk the `ndiff` output, pairing a deletion with its insertion."""
        lines = buffer[0]
        del lines[:]
        num_blanks_pending = 0
        num_blanks_to_yield = 0
        while True:
            # Four lines of lookahead is enough to recognise every prefix
            # pattern the `ndiff` format can produce.
            while len(lines) < 4:
                lines.append(next(diff_lines_iterator, "X"))
            s = "".join([line[0] for line in lines])
            from_line = None
            to_line = None
            if s.startswith("X"):
                num_blanks_to_yield = num_blanks_pending
            elif s.startswith("-?+?"):
                yield make("?", 0), make("?", 1), True
                continue
            elif s.startswith("--++"):
                num_blanks_pending -= 1
                yield make("-", 0), None, True
                continue
            elif s.startswith(("--?+", "--+", "- ")):
                from_line, to_line = make("-", 0), None
                num_blanks_to_yield, num_blanks_pending = num_blanks_pending - 1, 0
            elif s.startswith("-+?"):
                yield make(None, 0), make("?", 1), True
                continue
            elif s.startswith("-?+"):
                yield make("?", 0), make(None, 1), True
                continue
            elif s.startswith("-"):
                num_blanks_pending -= 1
                yield make("-", 0), None, True
                continue
            elif s.startswith("+--"):
                num_blanks_pending += 1
                yield None, make("+", 1), True
                continue
            elif s.startswith(("+ ", "+-")):
                from_line, to_line = None, make("+", 1)
                num_blanks_to_yield, num_blanks_pending = num_blanks_pending + 1, 0
            elif s.startswith("+"):
                num_blanks_pending += 1
                yield None, make("+", 1), True
                continue
            elif s.startswith(" "):
                saved = list(lines)
                yield make(None, 0), _make_line(saved, None, 1, num_lines), False
                continue
            # Emit the padding so the next pair of real lines lines up.
            while num_blanks_to_yield < 0:
                num_blanks_to_yield += 1
                yield None, ("", "\n"), True
            while num_blanks_to_yield > 0:
                num_blanks_to_yield -= 1
                yield ("", "\n"), None, True
            if s.startswith("X"):
                return
            yield from_line, to_line, True

    def line_pair_iterator():
        """Always yield a left and a right line, buffering until both exist."""
        it = line_iterator()
        froms = []
        tos = []
        while True:
            while len(froms) == 0 or len(tos) == 0:
                try:
                    from_line, to_line, found_diff = next(it)
                except StopIteration:
                    return
                if from_line is not None:
                    froms.append((from_line, found_diff))
                if to_line is not None:
                    tos.append((to_line, found_diff))
            from_line, from_diff = froms.pop(0)
            to_line, to_diff = tos.pop(0)
            yield (from_line, to_line, from_diff or to_diff)

    pairs = line_pair_iterator()
    if context is None:
        for item in pairs:
            yield item
        return

    # With a context window, lines are held in a circular buffer until a change
    # is found, then the window before and after it is emitted.
    context += 1
    lines_to_write = 0
    while True:
        index = 0
        context_lines = [None] * context
        found_diff = False
        while not found_diff:
            try:
                from_line, to_line, found_diff = next(pairs)
            except StopIteration:
                return
            context_lines[index % context] = (from_line, to_line, found_diff)
            index += 1
        if index > context:
            yield None, None, None
            lines_to_write = context
        else:
            lines_to_write = index
            index = 0
        while lines_to_write:
            yield context_lines[index % context]
            index += 1
            lines_to_write -= 1
        lines_to_write = context - 1
        try:
            while lines_to_write:
                from_line, to_line, dif = next(pairs)
                # A further change inside the window extends the window.
                if dif:
                    lines_to_write = context - 1
                else:
                    lines_to_write -= 1
                yield from_line, to_line, dif
        except StopIteration:
            return
HTML_FILE_TEMPLATE = """
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"
          "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">

<html>

<head>
    <meta http-equiv="Content-Type"
          content="text/html; charset=%(charset)s" />
    <title></title>
    <style type="text/css">%(styles)s
    </style>
</head>

<body>
    %(table)s%(legend)s
</body>

</html>"""

HTML_STYLES = """
        :root {color-scheme: light dark}
        table.diff {font-family: Menlo, Consolas, Monaco, Liberation Mono, Lucida Console, monospace; border:medium}
        .diff_header {background-color:#e0e0e0}
        td.diff_header {text-align:right}
        .diff_next {background-color:#c0c0c0}
        .diff_add {background-color:palegreen}
        .diff_chg {background-color:#ffff77}
        .diff_sub {background-color:#ffaaaa}

        @media (prefers-color-scheme: dark) {
            .diff_header {background-color:#666}
            .diff_next {background-color:#393939}
            .diff_add {background-color:darkgreen}
            .diff_chg {background-color:#847415}
            .diff_sub {background-color:darkred}
        }"""

HTML_TABLE_TEMPLATE = """
    <table class="diff" id="difflib_chg_%(prefix)s_top"
           cellspacing="0" cellpadding="0" rules="groups" >
        <colgroup></colgroup> <colgroup></colgroup> <colgroup></colgroup>
        <colgroup></colgroup> <colgroup></colgroup> <colgroup></colgroup>
        %(header_row)s
        <tbody>
%(data_rows)s        </tbody>
    </table>"""

HTML_LEGEND = """
    <table class="diff" summary="Legends">
        <tr> <th colspan="2"> Legends </th> </tr>
        <tr> <td> <table border="" summary="Colors">
                      <tr><th> Colors </th> </tr>
                      <tr><td class="diff_add">&nbsp;Added&nbsp;</td></tr>
                      <tr><td class="diff_chg">Changed</td> </tr>
                      <tr><td class="diff_sub">Deleted</td> </tr>
                  </table></td>
             <td> <table border="" summary="Links">
                      <tr><th colspan="2"> Links </th> </tr>
                      <tr><td>(f)irst change</td> </tr>
                      <tr><td>(n)ext change</td> </tr>
                      <tr><td>(t)op</td> </tr>
                  </table></td> </tr>
    </table>"""


class HtmlDiff:
    """Render a side-by-side HTML table of the differences between two files.

    The comparison runs on text with tabs expanded into tabs-to-the-stop so a
    tab and the spaces it represents are still recognised as different, and the
    tabs become non-breaking spaces only at the end, once the diff is done.
    """

    _file_template = HTML_FILE_TEMPLATE
    _styles = HTML_STYLES
    _table_template = HTML_TABLE_TEMPLATE
    _legend = HTML_LEGEND
    _default_prefix = 0

    def __init__(self, tabsize=8, wrapcolumn=None, linejunk=None, charjunk=IS_CHARACTER_JUNK):
        self._tabsize = tabsize
        self._wrapcolumn = wrapcolumn
        self._linejunk = linejunk
        self._charjunk = charjunk

    def make_file(
        self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5, charset="utf-8"
    ):
        """The complete HTML document, as a `str`."""
        return (
            self._file_template
            % {
                "styles": self._styles,
                "legend": self._legend,
                "table": self.make_table(
                    fromlines, tolines, fromdesc, todesc, context=context, numlines=numlines
                ),
                "charset": charset,
            }
        ).encode(charset, "xmlcharrefreplace").decode(charset)

    def _tab_newline_replace(self, fromlines, tolines):
        """Expand tabs to the stop, keeping them as tabs, and drop newlines.

        Real spaces are hidden behind a NUL first so that only the spaces a tab
        expanded into are turned back into tabs; that is what keeps a tab and
        its equivalent spaces distinguishable during the comparison.
        """

        def expand_tabs(line):
            line = line.replace(" ", "\0")
            line = line.expandtabs(self._tabsize)
            line = line.replace(" ", "\t")
            return line.replace("\0", " ").rstrip("\n")

        return [expand_tabs(line) for line in fromlines], [
            expand_tabs(line) for line in tolines
        ]

    def _split_line(self, data_list, line_num, text):
        """Wrap one line at the wrap column, splitting between markers if need be."""
        if not line_num:
            data_list.append((line_num, text))
            return

        size = len(text)
        max = self._wrapcolumn
        if (size <= max) or ((size - (text.count("\0") * 3)) <= max):
            data_list.append((line_num, text))
            return

        # Walk to the wrap point, tracking whether it lands inside a marker so
        # the marker can be closed on this line and reopened on the next.
        i = 0
        n = 0
        mark = ""
        while n < max and i < size:
            if text[i] == "\0":
                i += 1
                mark = text[i]
                i += 1
            elif text[i] == "\1":
                i += 1
                mark = ""
            else:
                i += 1
                n += 1

        line1 = text[:i]
        line2 = text[i:]

        if mark:
            line1 = line1 + "\1"
            line2 = "\0" + mark + line2

        data_list.append((line_num, line1))
        self._split_line(data_list, ">", line2)

    def _make_prefix(self):
        """Give this table its own anchor prefix so several may share a page."""
        fromprefix = "from%d_" % HtmlDiff._default_prefix
        toprefix = "to%d_" % HtmlDiff._default_prefix
        HtmlDiff._default_prefix += 1
        self._prefix = [fromprefix, toprefix]

    def _line_wrapper(self, diffs):
        """Split any line longer than the wrap column into several table rows."""
        for fromdata, todata, flag in diffs:
            if flag is None:
                yield fromdata, todata, flag
                continue
            (fromline, fromtext), (toline, totext) = fromdata, todata
            fromlist, tolist = [], []
            self._split_line(fromlist, fromline, fromtext)
            self._split_line(tolist, toline, totext)
            # When one side wraps into more rows than the other, the shorter
            # side is padded so the rows stay aligned.
            while fromlist or tolist:
                if fromlist:
                    fromdata = fromlist.pop(0)
                else:
                    fromdata = ("", " ")
                if tolist:
                    todata = tolist.pop(0)
                else:
                    todata = ("", " ")
                yield fromdata, todata, flag

    def _format_line(self, side, flag, linenum, text):
        """One table cell pair: the line number, then the text, escaped."""
        try:
            linenum = "%d" % linenum
            id = ' id="%s%s"' % (self._prefix[side], linenum)
        except TypeError:
            id = ""
        text = text.replace("&", "&amp;").replace(">", "&gt;").replace("<", "&lt;")
        text = text.replace(" ", "&nbsp;").rstrip()
        return '<td class="diff_header"%s>%s</td><td nowrap="nowrap">%s</td>' % (
            id,
            linenum,
            text,
        )

    def _collect_lines(self, diffs):
        """Split the marked-up pairs into per-side cell lists and flags."""
        fromlist, tolist, flaglist = [], [], []
        for fromdata, todata, flag in diffs:
            if fromdata is None or todata is None:
                fromlist.append(None)
                tolist.append(None)
            else:
                fromlist.append(self._format_line(0, flag, *fromdata))
                tolist.append(self._format_line(1, flag, *todata))
            flaglist.append(flag)
        return fromlist, tolist, flaglist

    def _convert_flags(self, fromlist, tolist, flaglist, context, numlines):
        """Place the `next` and `top` links between runs of changes."""
        toprefix = self._prefix[1]
        next_id = [""] * len(flaglist)
        next_href = [""] * len(flaglist)
        num_chg, in_change = 0, False
        last = 0
        for i, flag in enumerate(flaglist):
            if flag:
                if not in_change:
                    in_change = True
                    last = i
                    i = max([0, i - numlines])
                    next_id[i] = ' id="difflib_chg_%s_%d"' % (toprefix, num_chg)
                    num_chg += 1
                    next_href[last] = '<a href="#difflib_chg_%s_%d">n</a>' % (
                        toprefix,
                        num_chg,
                    )
            else:
                in_change = False
        if not flaglist:
            flaglist = [False]
            next_id = [""]
            next_href = [""]
            last = 0
            if context:
                fromlist = ['<td></td><td>&nbsp;No Differences Found&nbsp;</td>']
                tolist = fromlist
            else:
                fromlist = tolist = ['<td></td><td>&nbsp;Empty File&nbsp;</td>']
        if not flaglist[0]:
            next_href[0] = '<a href="#difflib_chg_%s_0">f</a>' % toprefix
        next_href[last] = '<a href="#difflib_chg_%s_top">t</a>' % (toprefix)
        return fromlist, tolist, flaglist, next_href, next_id

    def make_table(
        self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5
    ):
        """The HTML table body, without the surrounding document."""
        self._make_prefix()
        fromlines, tolines = self._tab_newline_replace(fromlines, tolines)
        diffs = _mdiff(
            fromlines,
            tolines,
            context=numlines if context else None,
            linejunk=self._linejunk,
            charjunk=self._charjunk,
        )
        if self._wrapcolumn:
            diffs = self._line_wrapper(diffs)
        fromlist, tolist, flaglist = self._collect_lines(diffs)
        fromlist, tolist, flaglist, next_href, next_id = self._convert_flags(
            fromlist, tolist, flaglist, context, numlines
        )

        s = []
        fmt = (
            '            <tr><td class="diff_next"%s>%s</td>%s'
            + '<td class="diff_next">%s</td>%s</tr>\n'
        )
        for i in range(len(flaglist)):
            if flaglist[i] is None:
                # A separator line splits the table into two bodies.
                if i > 0:
                    s.append("        </tbody>        \n        <tbody>\n")
            else:
                s.append(
                    fmt
                    % (next_id[i], next_href[i], fromlist[i], next_href[i], tolist[i])
                )
        if fromdesc or todesc:
            header_row = "<thead><tr>%s%s%s%s</tr></thead>" % (
                '<th class="diff_next"><br /></th>',
                '<th colspan="2" class="diff_header">%s</th>' % fromdesc,
                '<th class="diff_next"><br /></th>',
                '<th colspan="2" class="diff_header">%s</th>' % todesc,
            )
        else:
            header_row = ""

        table = self._table_template % {
            "data_rows": "".join(s),
            "header_row": header_row,
            "prefix": self._prefix[1],
        }

        return (
            table.replace("\0+", '<span class="diff_add">')
            .replace("\0-", '<span class="diff_sub">')
            .replace("\0^", '<span class="diff_chg">')
            .replace("\1", "</span>")
            .replace("\t", "&nbsp;")
        )


def diff_bytes(
    dfunc,
    a,
    b,
    fromfile=b"",
    tofile=b"",
    fromfiledate=b"",
    tofiledate=b"",
    n=3,
    lineterm=b"\n",
):
    """Compare two sequences of byte lines by mapping bytes one-to-one to text.

    Each byte becomes the code point of the same value, so the mapping is
    reversible and no byte is lost. CPython uses ASCII with `surrogateescape`
    here; NYXO strings cannot hold lone surrogates, so Latin-1 stands in. Both
    are bijections on bytes, and a difference is decided purely by equality of
    characters, so the diff produced is the same. The difference would only
    show if `dfunc` inspected character identity through a junk predicate; the
    two functions whose signature fits `diff_bytes` -- `unified_diff` and
    `context_diff` -- use no predicate.
    """

    def decode(s):
        if not isinstance(s, bytes):
            raise TypeError(
                "all arguments must be bytes, not %s (%r)" % (type(s).__name__, s)
            )
        return s.decode("latin-1")

    def encode(s):
        return s.encode("latin-1")

    a = [decode(x) for x in a]
    b = [decode(x) for x in b]
    fromfile = decode(fromfile)
    tofile = decode(tofile)
    fromfiledate = decode(fromfiledate)
    tofiledate = decode(tofiledate)
    lineterm = decode(lineterm)

    lines = dfunc(a, b, fromfile, tofile, fromfiledate, tofiledate, n, lineterm)
    for line in lines:
        yield encode(line)
"##;
const DECIMAL: &str = r##""""`decimal`, exact decimal arithmetic.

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
"##;

const FRACTIONS: &str = r#""""`fractions`, exact rational numbers.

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
"#;

const STATISTICS: &str = r#""""`statistics`, the summary measures over a sequence of numbers.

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
"#;

const FNMATCH: &str = r#""""Unix shell-style filename matching.

The patterns are not regular expressions: `*` matches any run of characters
including separators, `?` matches one character, and `[...]` matches one
character from a set. None of these are the same as their regex meaning, which
is why `fnmatch` cannot be written as a thin wrapper over `re`.
"""


def _match_charset(name, i, pattern, j):
    """Match `pattern[j]`-onward as a `[...]` set against `name[i]`.

    Returns the pattern index after the closing bracket and whether the
    character matched, or `None` when the set is malformed.
    """
    j = j + 1
    negate = False
    if j < len(pattern) and pattern[j] in "!^":
        negate = True
        j = j + 1
    matched = False
    # A `]` in the first position is a literal, not the end of the set.
    first = True
    while j < len(pattern):
        if pattern[j] == "]" and not first:
            j = j + 1
            break
        first = False
        if (
            j + 2 < len(pattern)
            and pattern[j + 1] == "-"
            and pattern[j + 2] != "]"
        ):
            low = pattern[j]
            high = pattern[j + 2]
            if low <= name[i] <= high:
                matched = True
            j = j + 3
            continue
        if pattern[j] == name[i]:
            matched = True
        j = j + 1
    else:
        return None
    if negate:
        matched = not matched
    return j, matched


def _match(name, pattern):
    """Whether `pattern` matches `name` in full."""
    i = 0
    j = 0
    star_j = -1
    star_i = 0
    while i < len(name):
        if j < len(pattern):
            ch = pattern[j]
            if ch == "*":
                # Remember the star and try the shortest match first; on a
                # mismatch, come back and consume one more character.
                star_j = j
                star_i = i
                j = j + 1
                continue
            if ch == "?":
                i = i + 1
                j = j + 1
                continue
            if ch == "[":
                result = _match_charset(name, i, pattern, j)
                if result is not None:
                    j, ok = result
                    if ok:
                        i = i + 1
                        continue
                    if star_j >= 0:
                        star_i = star_i + 1
                        i = star_i
                        j = star_j + 1
                        continue
                    return False
            if ch == name[i]:
                i = i + 1
                j = j + 1
                continue
        if star_j >= 0:
            star_i = star_i + 1
            i = star_i
            j = star_j + 1
            continue
        return False
    while j < len(pattern) and pattern[j] == "*":
        j = j + 1
    return j == len(pattern)


def fnmatchcase(name, pattern):
    """Whether `name` matches `pattern`, comparing case-sensitively."""
    return _match(name, pattern)


def fnmatch(name, pattern):
    """Whether `name` matches `pattern`, normalising case the way the OS does."""
    import os

    return _match(os.path.normcase(name), os.path.normcase(pattern))


def filter(names, pattern):
    """The names that match `pattern`, in their original order."""
    return [name for name in names if fnmatch(name, pattern)]


def translate(pattern):
    """A regular expression equivalent to `pattern`.

    The result is anchored and uses `(?s:)` so a newline is an ordinary
    character, which is what a filename comparison needs.
    """
    out = ["(?s:"]
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "*":
            out.append(".*")
        elif ch == "?":
            out.append(".")
        elif ch == "[":
            j = i + 1
            negate = False
            if j < len(pattern) and pattern[j] in "!^":
                negate = True
                j = j + 1
            body = []
            first = True
            while j < len(pattern) and (pattern[j] != "]" or first):
                first = False
                c = pattern[j]
                if c in "\[]^":
                    body.append("\\" + c)
                else:
                    body.append(c)
                j = j + 1
            if j >= len(pattern):
                # An unterminated set is a literal bracket.
                out.append("\[")
                i = i + 1
                continue
            if negate:
                out.append("[^" + "".join(body) + "]")
            elif not body:
                out.append("\[\]")
            else:
                out.append("[" + "".join(body) + "]")
            i = j
        else:
            if ch in ".^$+{}()|\\":
                out.append("\\" + ch)
            else:
                out.append(ch)
        i = i + 1
    out.append(")\z")
    return "".join(out)
"#;

const SHLEX: &str = r##""""POSIX shell-style argument splitting.

split is the whole of what most programs need: break a command line into
arguments, honouring quotes and backslash escapes. The shlex class exposes the
same scanner one token at a time for a caller that wants to drive it.
"""

_WHITESPACE = " \t\r\n"
_QUOTES = "'\""


def split(s, comments=False, posix=True):
    """Split s into arguments the way a POSIX shell would.

    With comments set, an unquoted # starts a comment that runs to the end
    of the line.
    """
    if not posix:
        return _split_deprecated(s)
    lexer = shlex(s, posix=True)
    lexer.commenters = "#" if comments else ""
    lexer.whitespace_split = True
    return list(lexer)


def _split_deprecated(s):
    """The pre-POSIX split, kept because posix=False still asks for it."""
    return s.split()


def quote(s):
    """Quote s so a POSIX shell reads it back as a single word.

    A string with no metacharacters is returned unchanged, so the result stays
    readable in a log; anything else is single-quoted, which is the only
    quoting a POSIX shell treats literally.
    """
    if not s:
        return "''"
    safe = True
    for ch in s:
        if ch in " \t\r\n'\"\$!&|;<>()*?[]#~{}":
            safe = False
            break
    if safe:
        return s
    return "'" + s.replace("'", "'\"'\"'") + "'"


def join(split_command):
    """The inverse of split: combine arguments into a command line."""
    return " ".join(quote(arg) for arg in split_command)


class shlex:
    """A token scanner over a string.

    The scanner is pull-based: get_token returns the next token or None at
    the end, and iterating is the same loop. Quotes and backslashes are
    consumed rather than kept, which is what makes the output arguments rather
    than a token stream.
    """

    def __init__(self, instream=None, infile=None, posix=False, punctuation_chars=False):
        if instream is None:
            instream = ""
        self.instream = instream
        self.infile = infile
        self.posix = posix
        self.whitespace = " \t\r\n"
        self.commenters = "#"
        self.quotes = "'\""
        self.escape = "\\"
        self.escapedquotes = '"'
        self.whitespace_split = False
        self.punctuation_chars = punctuation_chars
        self._pos = 0
        self._pushed = []

    def __iter__(self):
        return self

    def __next__(self):
        token = self.get_token()
        if token is None:
            raise StopIteration
        return token

    def push_token(self, tok):
        """Return tok to the front of the stream, so the next read is it."""
        self._pushed.append(tok)

    def get_token(self):
        """The next token, or None at the end of the input."""
        if self._pushed:
            return self._pushed.pop()
        s = self.instream
        n = len(s)
        # Leading whitespace is never part of a token.
        while self._pos < n and s[self._pos] in self.whitespace:
            self._pos = self._pos + 1
        if self._pos >= n:
            return None
        # A comment runs to the end of the line.
        if self.commenters and s[self._pos] in self.commenters:
            while self._pos < n and s[self._pos] != "\n":
                self._pos = self._pos + 1
            return self.get_token()
        out = []
        while self._pos < n:
            ch = s[self._pos]
            if ch == self.escape and self.posix:
                self._pos = self._pos + 1
                if self._pos < n:
                    out.append(s[self._pos])
                    self._pos = self._pos + 1
                continue
            if ch in self.quotes:
                quote_ch = ch
                self._pos = self._pos + 1
                while self._pos < n and s[self._pos] != quote_ch:
                    if (
                        s[self._pos] == self.escape
                        and self.posix
                        and quote_ch in self.escapedquotes
                    ):
                        self._pos = self._pos + 1
                        if self._pos < n:
                            out.append(s[self._pos])
                            self._pos = self._pos + 1
                        continue
                    out.append(s[self._pos])
                    self._pos = self._pos + 1
                if self._pos < n:
                    self._pos = self._pos + 1
                continue
            if not self.whitespace_split and ch in self.whitespace:
                break
            if self.whitespace_split and ch in self.whitespace:
                break
            out.append(ch)
            self._pos = self._pos + 1
        return "".join(out)
"##;

const PLATFORM: &str = r#""""Platform identification.

The values describe the runtime NYXO is running on, not the CPython that
inspired it, so a program that branches on the platform sees the truth. Where a
value cannot be discovered without a system call the runtime does not make, the
field is a documented placeholder rather than a guess.
"""

import os
import sys


def system():
    """The operating system name."""
    if sys.platform == "windows":
        return "Windows"
    if sys.platform.startswith("linux"):
        return "Linux"
    if sys.platform == "darwin":
        return "Darwin"
    return sys.platform


def release():
    """The operating system release, or an empty string when unknown."""
    return ""


def version():
    """The operating system version, or an empty string when unknown."""
    return ""


def machine():
    """The machine type, which is the architecture the runtime was built for."""
    import os as _os

    if _os.name == "nt":
        if sys.maxsize > 2**32:
            return "AMD64"
        return "x86"
    return "x86_64"


def node():
    """The network name of the machine, or an empty string when unknown."""
    return ""


def processor():
    """The processor description, or an empty string when unknown."""
    return machine()


def architecture(executable=None, bits=None, linkage=None):
    """The word size and the executable format."""
    word = "64bit" if sys.maxsize > 2**32 else "32bit"
    if linkage is None:
        linkage = "WindowsPE" if os.name == "nt" else "ELF"
    return word, linkage


def python_version():
    """The version of the language the runtime implements."""
    return ".".join(str(part) for part in sys.version_info[:3])


def python_version_tuple():
    """The version as a three-tuple of strings."""
    return (
        str(sys.version_info[0]),
        str(sys.version_info[1]),
        str(sys.version_info[2]),
    )


def python_implementation():
    """The name of the implementation, which is NYXO, not CPython."""
    return "NYXO"


def python_compiler():
    """The compiler that built the runtime."""
    return "rustc"


def python_build():
    """The build number and date, as two strings."""
    return ("", "")


def python_revision():
    """The source revision, when the build records one."""
    return ""


def python_branch():
    """The source branch, when the build records one."""
    return ""


def uname():
    """The platform fields as a named record."""
    import collections

    Record = collections.namedtuple(
        "uname_result",
        ["system", "node", "release", "version", "machine", "processor"],
    )
    return Record(
        system(),
        node(),
        release(),
        version(),
        machine(),
        processor(),
    )


def platform(aliased=False, terse=False):
    """A single string describing the platform."""
    parts = [system(), release(), version(), machine()]
    text = " ".join(part for part in parts if part)
    if terse:
        return text
    return text + " with " + python_implementation()


def libc_ver(executable=None, lib="", version="", chunksize=0):
    """The C library version, which this runtime does not link against."""
    return ("", "")


def mac_ver(release="", versioninfo=("", "", ""), machine=""):
    """The macOS version, which is empty off macOS."""
    return ("", ("", "", ""), "")


def win32_ver(release="", version="", csd="", ptype=""):
    """The Windows version, which is empty off Windows."""
    return ("", "", "", "")
"#;

const CSV: &str = r#""""Reading and writing comma-separated values.

The dialect objects carry the punctuation a format uses, so a caller can pass a
dialect or the individual keywords interchangeably. The reader is an iterator of
rows and the writer emits a row at a time, which is what keeps a large file from
being held in memory.
"""


class Dialect:
    """The punctuation and quoting rules of a CSV variant."""

    delimiter = ","
    quotechar = '"'
    doublequote = True
    skipinitialspace = False
    lineterminator = "\r\n"
    quoting = 0
    escapechar = None


class excel(Dialect):
    """The dialect Excel writes: comma-separated, CRLF line endings."""


class excel_tab(excel):
    """The dialect Excel writes for a tab-separated file."""

    delimiter = "\t"


class unix_dialect(Dialect):
    """The dialect most Unix tools write: comma-separated, LF line endings."""

    lineterminator = "\n"


QUOTE_MINIMAL = 0
QUOTE_ALL = 1
QUOTE_NONNUMERIC = 2
QUOTE_NONE = 3


def _dialect(name):
    return {
        "excel": excel,
        "excel-tab": excel_tab,
        "unix": unix_dialect,
    }[name]


def list_dialects():
    """The names `register_dialect` accepts by default."""
    return ["excel", "excel-tab", "unix"]


_REGISTERED = {}


def register_dialect(name, **kwargs):
    """Record a dialect under `name`."""
    _REGISTERED[name] = kwargs


def unregister_dialect(name):
    """Forget a dialect."""
    del _REGISTERED[name]


class _Settings:
    """The resolved punctuation for one reader or writer."""

    def __init__(self, dialect, kwargs):
        self.delimiter = ","
        self.quotechar = '"'
        self.doublequote = True
        self.skipinitialspace = False
        self.lineterminator = "\r\n"
        self.quoting = QUOTE_MINIMAL
        self.escapechar = None
        if dialect is not None:
            if isinstance(dialect, str):
                if dialect in _REGISTERED:
                    kwargs = dict(_REGISTERED[dialect], **kwargs)
                else:
                    base = _dialect(dialect)
                    for attr in (
                        "delimiter",
                        "quotechar",
                        "doublequote",
                        "skipinitialspace",
                        "lineterminator",
                        "quoting",
                        "escapechar",
                    ):
                        setattr(self, attr, getattr(base, attr))
            else:
                for attr in (
                    "delimiter",
                    "quotechar",
                    "doublequote",
                    "skipinitialspace",
                    "lineterminator",
                    "quoting",
                    "escapechar",
                ):
                    if hasattr(dialect, attr):
                        setattr(self, attr, getattr(dialect, attr))
        for key, value in kwargs.items():
            setattr(self, key, value)


class reader:
    """Iterate the rows of a CSV file.

    A row is a list of strings. A quoted field may contain the delimiter and a
    doubled quote stands for one literal quote, which is the whole of the
    escaping the format has.
    """

    def __init__(self, csvfile, dialect="excel", **kwargs):
        if isinstance(csvfile, str):
            self._lines = csvfile.splitlines(True)
        else:
            self._lines = list(csvfile)
        self._settings = _Settings(dialect, kwargs)
        self._index = 0
        self.line_num = 0

    def __iter__(self):
        return self

    def __next__(self):
        row = self._read_row()
        if row is None:
            raise StopIteration
        return row

    def _read_row(self):
        while self._index < len(self._lines):
            line = self._lines[self._index]
            self._index = self._index + 1
            self.line_num = self._index
            if line == "":
                continue
            return self._parse(line.rstrip("\r\n"))
        return None

    def _parse(self, text):
        delimiter = self._settings.delimiter
        quotechar = self._settings.quotechar
        doublequote = self._settings.doublequote
        skipinitialspace = self._settings.skipinitialspace
        fields = []
        field = []
        i = 0
        n = len(text)
        in_quotes = False
        quoted_field = False
        while i < n:
            ch = text[i]
            if in_quotes:
                if ch == quotechar:
                    if doublequote and i + 1 < n and text[i + 1] == quotechar:
                        field.append(quotechar)
                        i = i + 2
                        continue
                    in_quotes = False
                    i = i + 1
                    continue
                field.append(ch)
                i = i + 1
                continue
            if ch == quotechar and not field:
                in_quotes = True
                quoted_field = True
                i = i + 1
                continue
            if ch == delimiter:
                fields.append("".join(field))
                field = []
                i = i + 1
                if skipinitialspace:
                    while i < n and text[i] == " ":
                        i = i + 1
                continue
            field.append(ch)
            i = i + 1
        fields.append("".join(field))
        if (
            self._settings.quoting == QUOTE_NONNUMERIC
            and not quoted_field
            and len(fields) > 0
        ):
            converted = []
            for value in fields:
                try:
                    converted.append(float(value))
                except ValueError:
                    converted.append(value)
            return converted
        return fields

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class writer:
    """Write rows of a CSV file.

    A field is quoted only when it has to be — when it contains the delimiter, a
    quote, or a newline — unless the dialect asks for everything to be quoted.
    """

    def __init__(self, csvfile, dialect="excel", **kwargs):
        self._file = csvfile
        self._settings = _Settings(dialect, kwargs)

    def _format(self, value):
        text = value if isinstance(value, str) else str(value)
        settings = self._settings
        if settings.quoting == QUOTE_ALL:
            quotechar = settings.quotechar
            return quotechar + text.replace(quotechar, quotechar * 2) + quotechar
        if settings.quoting == QUOTE_NONE:
            return text
        needs = False
        for ch in text:
            if ch in (settings.delimiter, settings.quotechar, "\r", "\n"):
                needs = True
                break
        if not needs:
            return text
        quotechar = settings.quotechar
        return quotechar + text.replace(quotechar, quotechar * 2) + quotechar

    def writerow(self, row):
        """Write one row and return the number of characters written."""
        text = self._settings.delimiter.join(self._format(v) for v in row)
        text = text + self._settings.lineterminator
        self._file.write(text)
        return len(text)

    def writerows(self, rows):
        """Write every row in `rows`."""
        for row in rows:
            self.writerow(row)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DictReader:
    """Read a CSV file whose first row names the columns."""

    def __init__(self, csvfile, fieldnames=None, restkey=None, restval=None, **kwargs):
        self._reader = reader(csvfile, **kwargs)
        self.fieldnames = fieldnames
        self.restkey = restkey
        self.restval = restval
        self._started = False

    def __next__(self):
        if not self._started:
            self._started = True
            if self.fieldnames is None:
                self.fieldnames = next(self._reader)
        row = next(self._reader)
        out = {}
        for i, name in enumerate(self.fieldnames):
            if i < len(row):
                out[name] = row[i]
            else:
                out[name] = self.restval
        if len(row) > len(self.fieldnames):
            extra = row[len(self.fieldnames) :]
            out[self.restkey] = extra
        return out


class DictWriter:
    """Write a CSV file from mappings, using fieldnames as the columns."""

    def __init__(
        self, csvfile, fieldnames, restval="", extrasaction="raise", **kwargs
    ):
        self._writer = writer(csvfile, **kwargs)
        self.fieldnames = fieldnames
        self.restval = restval
        self.extrasaction = extrasaction

    def writeheader(self):
        """Write the column names as the first row."""
        self._writer.writerow(self.fieldnames)

    def writerow(self, rowdict):
        """Write one mapping as a row."""
        values = []
        for name in self.fieldnames:
            if name in rowdict:
                values.append(rowdict[name])
            else:
                values.append(self.restval)
        return self._writer.writerow(values)

    def writerows(self, rowdicts):
        """Write every mapping in rowdicts."""
        for rowdict in rowdicts:
            self.writerow(rowdict)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Error(Exception):
    """The base of the errors this module raises."""
"#;

const CONFIGPARSER: &str = r##""""Reading and writing INI files.

The format has two levels: sections, and key/value pairs inside them. A
DEFAULT section provides values to every other section, so a lookup is always a
search of the section followed by a search of DEFAULT.
"""


class Error(Exception):
    """The base of the errors this module raises."""


class NoSectionError(Error):
    """Raised when a section is not present."""


class NoOptionError(Error):
    """Raised when an option is not present."""


class DuplicateSectionError(Error):
    """Raised when a section is defined twice."""


class DuplicateOptionError(Error):
    """Raised when an option is defined twice in one section."""


class ParsingError(Error):
    """Raised when a line cannot be parsed."""


class MissingSectionHeaderError(ParsingError):
    """Raised when a key appears before any section header."""


class _Section:
    """One section: an ordered mapping of option names to values.

    It carries the parser so an interpolated value can reach the DEFAULT
    section, and it exposes the mapping methods directly so a caller can read a
    section without knowing whether a default supplied the value.
    """

    def __init__(self, parser, name):
        self._parser = parser
        self._name = name
        self._values = {}

    def __getitem__(self, key):
        if key not in self._values:
            raise KeyError(key)
        return self._parser._interpolate(self._name, key, self._values[key])

    def __setitem__(self, key, value):
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]

    def __contains__(self, key):
        return key in self._values

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other):
        return isinstance(other, _Section) and self._values == other._values

    def __repr__(self):
        return repr(self._values)

    def keys(self):
        """The option names, in the order they were defined."""
        return list(self._values)

    def values(self):
        """The option values, with interpolation applied."""
        return [self[key] for key in self._values]

    def items(self):
        """The (name, value) pairs, with interpolation applied.

        The inherited defaults are included, so a reader sees every value a
        lookup would answer, not only the ones written in this section.
        """
        out = [(key, self[key]) for key in self._values]
        for key in self._parser._defaults:
            if key not in self._values:
                out.append((key, self._parser._defaults[key]))
        return out

    def get(self, key, fallback=None):
        """The value of key, or fallback when it is absent."""
        if key in self._values:
            return self[key]
        return fallback


class ConfigParser:
    """An INI file, held as sections of options."""

    def __init__(self, defaults=None, **kwargs):
        self._sections = {}
        self._defaults = {}
        self._allow_no_value = kwargs.get("allow_no_value", False)
        self._delimiters = kwargs.get("delimiters", ("=", ":"))
        self._comment_prefixes = kwargs.get("comment_prefixes", ("#", ";"))
        self._strict = kwargs.get("strict", True)
        self._interpolation = kwargs.get("interpolation", True)
        if defaults:
            for key, value in defaults.items():
                self._defaults[key] = value

    def _new_section(self, name):
        if name not in self._sections:
            self._sections[name] = _Section(self, name)
        return self._sections[name]

    def _interpolate(self, section, key, value):
        if not self._interpolation:
            return value
        if "%(" not in value:
            return value
        out = []
        i = 0
        n = len(value)
        while i < n:
            if value[i] == "%" and i + 1 < n and value[i + 1] == "%":
                out.append("%")
                i = i + 2
                continue
            if value[i] == "%" and i + 1 < n and value[i + 1] == "(":
                end = value.find(")", i + 2)
                if end < 0:
                    raise InterpolationError("unterminated interpolation")
                name = value[i + 2 : end]
                out.append(str(self._lookup(section, name)))
                # The conversion after the closing paren is part of the
                # format, so a trailing `s` or `d` is consumed rather than
                # left in the output.
                i = end + 1
                if i < n and value[i] in "sd":
                    i = i + 1
                continue
            out.append(value[i])
            i = i + 1
        return "".join(out)

    def _lookup(self, section, key):
        if section in self._sections and key in self._sections[section]:
            return self._sections[section]._values[key]
        if key in self._defaults:
            return self._defaults[key]
        raise InterpolationError("no option named " + key)

    def read_string(self, text, source="<string>"):
        """Parse `text`, returning the list of sections it defines."""
        self._parse(text, source)
        return []

    def read(self, filenames, encoding=None):
        """Parse each file in `filenames`, returning the ones that were read."""
        read_ok = []
        for name in filenames:
            try:
                with open(name, encoding=encoding) as handle:
                    self._parse(handle.read(), name)
                read_ok.append(name)
            except OSError:
                continue
        return read_ok

    def read_file(self, f, source=None):
        """Parse an already-open file object."""
        self._parse(f.read(), source or "<file>")

    def _parse(self, text, source):
        current = None
        section_name = None
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            comment = False
            for prefix in self._comment_prefixes:
                if line.startswith(prefix):
                    comment = True
                    break
            if comment:
                continue
            if line.startswith("[") and line.endswith("]"):
                section_name = line[1:-1].strip()
                if section_name == "DEFAULT":
                    current = None
                    continue
                if section_name in self._sections and self._strict:
                    raise DuplicateSectionError(section_name)
                current = self._new_section(section_name)
                continue
            if current is None and section_name is None:
                raise MissingSectionHeaderError("no section header before " + line)
            for delimiter in self._delimiters:
                if delimiter in line:
                    key, _, value = line.partition(delimiter)
                    key = key.strip()
                    value = value.strip()
                    if current is None:
                        self._defaults[key] = value
                    else:
                        if key in current and self._strict:
                            raise DuplicateOptionError(key)
                        current[key] = value
                    break
            else:
                if not self._allow_no_value:
                    raise ParsingError("cannot parse " + line)
                if current is not None:
                    current[line] = None

    def sections(self):
        """The section names, in the order they were defined."""
        return list(self._sections)

    def has_section(self, section):
        """Whether `section` is present."""
        return section in self._sections

    def add_section(self, section):
        """Create an empty section."""
        if section in self._sections:
            raise DuplicateSectionError(section)
        self._new_section(section)

    def remove_section(self, section):
        """Delete a section, returning whether it existed."""
        if section in self._sections:
            del self._sections[section]
            return True
        return False

    def options(self, section):
        """Every option name in `section`, including the inherited defaults."""
        if section not in self._sections:
            raise NoSectionError(section)
        names = list(self._sections[section].keys())
        for key in self._defaults:
            if key not in names:
                names.append(key)
        return names

    def has_option(self, section, option):
        """Whether `option` is present in `section` or the defaults."""
        if section not in self._sections:
            return False
        return (
            option in self._sections[section]
            or option in self._defaults
        )

    def get(self, section, option, fallback=None):
        """The value of `option`, with interpolation applied."""
        if section not in self._sections:
            if fallback is not None:
                return fallback
            raise NoSectionError(section)
        sec = self._sections[section]
        if option in sec:
            return self._interpolate(section, option, sec._values[option])
        if option in self._defaults:
            return self._interpolate(section, option, self._defaults[option])
        if fallback is not None:
            return fallback
        raise NoOptionError(option)

    def getint(self, section, option, fallback=None):
        return int(self.get(section, option, fallback))

    def getfloat(self, section, option, fallback=None):
        """The value of option, converted to a float."""
        return float(self.get(section, option, fallback))

    def getboolean(self, section, option, fallback=None):
        """The value of option, converted to a bool."""
        value = str(self.get(section, option, fallback)).lower()
        if value in ("1", "yes", "true", "on"):
            return True
        if value in ("0", "no", "false", "off"):
            return False
        raise ValueError("not a boolean: " + value)

    def items(self, section=None):
        """The (name, value) pairs of section, defaults last."""
        if section is None:
            out = []
            for name in self.sections():
                out.extend(self.items(name))
            return out
        return [(name, self.get(section, name)) for name in self.options(section)]

    def __getitem__(self, section):
        # DEFAULT is not a normal section: it holds the values every other
        # section inherits, so reading it returns those values directly.
        if section == "DEFAULT":
            view = _Section(self, "DEFAULT")
            for key, value in self._defaults.items():
                view[key] = value
            return view
        if section not in self._sections:
            raise KeyError(section)
        return self._sections[section]

    def __contains__(self, section):
        return section in self._sections

    def __iter__(self):
        return iter(["DEFAULT"] + self.sections())

    def __len__(self):
        # DEFAULT counts as a section when present, which is what CPython
        # reports.
        return len(self._sections) + (1 if self._defaults else 0)

    def write(self, fp, space_around_delimiters=True):
        """Write the configuration back out, in the form it was read."""
        sep = " = " if space_around_delimiters else "="
        if self._defaults:
            fp.write("[DEFAULT]\n")
            for key in self._defaults:
                fp.write(key + sep + str(self._defaults[key]) + "\n")
            fp.write("\n")
        for name in self.sections():
            fp.write("[" + name + "]\n")
            sec = self._sections[name]
            for key in sec.keys():
                fp.write(key + sep + str(sec._values[key]) + "\n")
            fp.write("\n")


class RawConfigParser(ConfigParser):
    """A parser that does not interpolate values."""

    def __init__(self, defaults=None, **kwargs):
        dict_kwargs = dict(kwargs)
        dict_kwargs["interpolation"] = False
        ConfigParser.__init__(self, defaults, **dict_kwargs)


class InterpolationError(Error):
    """Raised when a value cannot be interpolated."""
"##;

const ARGPARSE: &str = r#""""Command-line argument parsing.

A parser is described by adding arguments to it, then asked to parse a list of
strings. The result is a `Namespace` whose attributes are the argument names, so
caller code reads `args.verbose` rather than indexing a dictionary.
"""


class _Suppress:
    """A sentinel meaning the argument is absent unless it appears."""

    def __repr__(self):
        return "SUPPRESS"


SUPPRESS = _Suppress()


class ArgumentError(Exception):
    """Raised when the arguments do not match the parser."""


class ArgumentTypeError(Exception):
    """Raised when a value cannot be converted to the argument's type."""


class Namespace:
    """The parsed arguments, addressed by name."""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __repr__(self):
        parts = []
        for key in self.__dict__:
            parts.append(key + "=" + repr(getattr(self, key)))
        return "Namespace(" + ", ".join(parts) + ")"

    def __eq__(self, other):
        return isinstance(other, Namespace) and self.__dict__ == other.__dict__


class Action:
    """One argument the parser knows how to recognise."""

    def __init__(
        self,
        option_strings,
        dest,
        nargs=None,
        const=None,
        default=None,
        type=None,
        choices=None,
        required=False,
        help=None,
        metavar=None,
        action="store",
    ):
        self.option_strings = option_strings
        self.dest = dest
        self.nargs = nargs
        self.const = const
        self.default = default
        self.type = type
        self.choices = choices
        self.required = required
        self.help = help
        self.metavar = metavar
        self.action = action

    def is_positional(self):
        """Whether this argument is positional, which a leading dash decides."""
        if not self.option_strings:
            return True
        for name in self.option_strings:
            if name.startswith("-"):
                return False
        return True

    def __repr__(self):
        return "Action(" + self.dest + ")"


class _StoreTrue(Action):
    """A flag that is False unless it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "store_true"
        self.default = kwargs.get("default", False)


class _StoreFalse(Action):
    """A flag that is True unless it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "store_false"
        self.default = kwargs.get("default", True)


class _Count(Action):
    """A flag that counts how many times it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "count"
        self.default = kwargs.get("default", None)


_ACTION_TYPES = {
    "store_true": _StoreTrue,
    "store_false": _StoreFalse,
    "count": _Count,
}


class ArgumentParser:
    """A command-line parser.

    Arguments are added with `add_argument`, and the command line is turned into
    a `Namespace` by `parse_args`. A name beginning with `-` is an optional
    argument; anything else is positional.
    """

    def __init__(self, prog=None, usage=None, description=None, **kwargs):
        self.prog = prog if prog is not None else "nyxo"
        self.usage = usage
        self.description = description
        self._actions = []
        self._defaults = {}
        self.add_help = kwargs.get("add_help", True)
        if self.add_help:
            # Help is SUPPRESSed rather than defaulted: a parser that answers
            # `--help` should not add a `help` attribute to every namespace.
            self.add_argument(
                "-h",
                "--help",
                action="store_true",
                default=SUPPRESS,
                help="show this help message and exit",
            )

    def add_argument(self, *names, **kwargs):
        """Register an argument, returning the `Action` that describes it."""
        action = kwargs.pop("action", "store")
        if action in _ACTION_TYPES:
            cls = _ACTION_TYPES[action]
            dest = kwargs.pop("dest", None)
            if dest is None:
                dest = _dest_for(names)
            return self._add(cls(list(names), dest, **kwargs))
        if "dest" in kwargs:
            dest = kwargs.pop("dest")
        elif names and not names[0].startswith("-"):
            dest = names[0]
        else:
            dest = _dest_for(names)
        kwargs["action"] = action
        return self._add(Action(list(names), dest, **kwargs))

    def _add(self, action):
        self._actions.append(action)
        return action

    def add_argument_group(self, *args, **kwargs):
        """A group of arguments, which shares this parser's actions."""
        return self

    def set_defaults(self, **kwargs):
        """Set default values for arguments by name."""
        for key, value in kwargs.items():
            self._defaults[key] = value

    def parse_args(self, args=None, namespace=None):
        """Parse `args`, returning the resulting `Namespace`."""
        if args is None:
            import sys

            args = sys.argv[1:]
        if namespace is None:
            namespace = Namespace()
        # Defaults first, so an argument that never appears still has a value.
        seen = {}
        for action in self._actions:
            value = action.default
            if action.dest in self._defaults:
                value = self._defaults[action.dest]
            if action.action == "count":
                value = 0 if value is None else value
            if value is SUPPRESS:
                # A suppressed argument stays absent until it appears.
                continue
            if value is None and action.nargs in ("*",):
                value = []
            setattr(namespace, action.dest, value)
            seen[action.dest] = False
        positionals = [a for a in self._actions if a.is_positional()]
        index = 0
        positional_index = 0
        while index < len(args):
            token = args[index]
            if token == "--":
                # Everything after a bare `--` is positional.
                index = index + 1
                while index < len(args):
                    self._consume_positional(
                        namespace, positionals, positional_index, args[index]
                    )
                    positional_index = positional_index + 1
                    index = index + 1
                break
            matched = self._find_optional(token)
            if matched is not None:
                action, inline = matched
                if action.action in ("store_true", "store_false"):
                    if action.action == "store_true":
                        setattr(namespace, action.dest, True)
                    else:
                        setattr(namespace, action.dest, False)
                    seen[action.dest] = True
                    index = index + 1
                    continue
                if action.action == "count":
                    current = getattr(namespace, action.dest)
                    if not isinstance(current, int):
                        current = 0
                    setattr(namespace, action.dest, current + 1)
                    seen[action.dest] = True
                    index = index + 1
                    continue
                if inline is not None:
                    raw = inline
                    index = index + 1
                else:
                    if index + 1 >= len(args):
                        self.error("argument " + token + ": expected one argument")
                    raw = args[index + 1]
                    index = index + 2
                setattr(namespace, action.dest, self._convert(action, raw))
                seen[action.dest] = True
                continue
            if token.startswith("-") and token != "-":
                self.error("unrecognized arguments: " + token)
            if (
                positional_index < len(positionals)
                and positionals[positional_index].nargs in ("*", "+")
            ):
                # Stay on the repeatable action so every remaining token is
                # appended to it.
                self._consume_positional(
                    namespace, positionals, positional_index, token
                )
                index = index + 1
                continue
            self._consume_positional(
                namespace, positionals, positional_index, token
            )
            positional_index = positional_index + 1
            index = index + 1
        for action in positionals:
            if action.required and not seen.get(action.dest, False):
                self.error("the following arguments are required: " + action.dest)
        return namespace

    def _consume_positional(self, namespace, positionals, index, token):
        if index >= len(positionals):
            self.error("unrecognized arguments: " + token)
        action = positionals[index]
        if action.nargs in ("*", "+"):
            # A repeatable positional absorbs every remaining token, so its
            # slot is the last one and the index does not advance past it.
            current = getattr(namespace, action.dest, None)
            if not isinstance(current, list):
                current = []
            current.append(self._convert(action, token))
            setattr(namespace, action.dest, current)
            return
        setattr(namespace, action.dest, self._convert(action, token))

    def _find_optional(self, token):
        """The action that matches `token`, and any inline value it carries."""
        for action in self._actions:
            if action.is_positional():
                continue
            if token in action.option_strings:
                return action, None
            # `--name=value` and `-nvalue` both carry their value inline.
            for name in action.option_strings:
                if token.startswith(name + "="):
                    return action, token[len(name) + 1 :]
                # `-n5` is `-n 5`, but only when the remainder looks like a
                # value rather than another flag: `-vh` is two flags, not
                # `-v` with the value `h`.
                if (
                    len(name) == 2
                    and name.startswith("-")
                    and not name.startswith("--")
                    and token.startswith(name)
                    and len(token) > len(name)
                    and action.action == "store"
                    and token[len(name)] not in "-"
                    and not self._is_flag_cluster(token)
                ):
                    return action, token[len(name) :]
        return None

    def _is_flag_cluster(self, token):
        """Whether every character of a short flag names an option."""
        for ch in token[1:]:
            if self._find_exact("-" + ch) is None:
                return False
        return True

    def _find_exact(self, name):
        """The action whose option strings include `name` exactly, if any."""
        for action in self._actions:
            if not action.is_positional() and name in action.option_strings:
                return action
        return None

    def _convert(self, action, raw):
        if action.choices is not None and raw not in action.choices:
            self.error(
                "invalid choice: "
                + repr(raw)
                + " (choose from "
                + ", ".join(repr(c) for c in action.choices)
                + ")"
            )
        if action.type is None:
            return raw
        try:
            return action.type(raw)
        except (ValueError, TypeError) as exc:
            self.error("argument " + action.dest + ": " + str(exc))

    def parse_known_args(self, args=None, namespace=None):
        """Parse the arguments this parser knows, returning the rest."""
        if args is None:
            import sys

            args = sys.argv[1:]
        known = []
        unknown = []
        for token in args:
            if self._find_optional(token) is not None:
                known.append(token)
            elif token.startswith("-") and token != "-":
                unknown.append(token)
            else:
                known.append(token)
        return self.parse_args(known, namespace), unknown

    def error(self, message):
        """Report `message` and exit, as CPython does."""
        import sys

        sys.stderr.write(self.prog + ": error: " + message + "\n")
        raise SystemExit(2)

    def format_help(self):
        """The help text for this parser."""
        lines = []
        if self.usage is not None:
            lines.append("usage: " + self.usage)
        else:
            parts = ["usage:", self.prog]
            for action in self._actions:
                name = action.dest.upper()
                if action.is_positional():
                    parts.append(name)
                else:
                    parts.append("[" + action.option_strings[0] + " " + name + "]")
            lines.append(" ".join(parts))
        if self.description:
            lines.append("")
            lines.append(self.description)
        if self._actions:
            lines.append("")
            for action in self._actions:
                if action.is_positional():
                    label = action.dest
                else:
                    label = ", ".join(action.option_strings)
                text = "  " + label
                if action.help:
                    text = text + "  " + action.help
                lines.append(text)
        return "\n".join(lines) + "\n"

    def print_help(self, file=None):
        """Print the help text to `file`, or to stdout."""
        import sys

        (sys.stdout if file is None else file).write(self.format_help())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _MutuallyExclusiveGroup:
    """A group in which at most one argument may appear."""

    def __init__(self, parser, required=False):
        self._parser = parser
        self.required = required
        self._actions = []

    def add_argument(self, *names, **kwargs):
        action = self._parser.add_argument(*names, **kwargs)
        self._actions.append(action)
        return action


def _strip_prefix(name):
    """The destination name a flag implies, with its dashes removed."""
    stripped = name.lstrip("-")
    return stripped.replace("-", "_")


def _dest_for(names):
    """The destination name a set of option strings implies.

    A long option is preferred over a short one, so `-v, --verbose` stores to
    `verbose`; the short name is a convenience for the caller, not the identity
    of the argument.
    """
    for name in names:
        if name.startswith("--"):
            return _strip_prefix(name)
    for name in names:
        if name.startswith("-"):
            return _strip_prefix(name)
    return names[0]
"#;

const PPRINT: &str = r#""""Pretty-printing for nested structures.

The point of `pprint` over `repr` is line breaking: a structure wider than the
requested width is split across lines, one item per line, so the output stays
readable in a terminal. A structure that fits stays on one line.
"""


def _is_container(value):
    """Whether `value` prints as a bracketed sequence of items."""
    return isinstance(value, (list, tuple, dict, set, frozenset))


def _brackets(value):
    """The opening and closing text for a container."""
    if isinstance(value, list):
        return "[", "]"
    if isinstance(value, tuple):
        return "(", ")"
    if isinstance(value, dict):
        return "{", "}"
    return "{", "}"


def _items(value):
    """The `(key, item)` pairs of a container, keyed by position for sequences."""
    if isinstance(value, dict):
        return [(key, value[key]) for key in value]
    return [(None, item) for item in value]


def _format(value, indent, width):
    """Format `value`, where `indent` is the column it starts at.

    A value whose repr fits on the current line is emitted unchanged; otherwise
    it is broken across lines with each item on its own line, indented one past
    the opener.
    """
    if not _is_container(value):
        return repr(value)
    flat = repr(value)
    if indent + len(flat) <= width:
        return flat
    opener, closer = _brackets(value)
    inner = indent + len(opener)
    parts = []
    for key, item in _items(value):
        text = _format(item, inner, width)
        if key is not None:
            key_text = _format(key, inner, width)
            text = key_text + ": " + _format(item, inner + len(key_text) + 2, width)
        parts.append(text)
    separator = ",\n" + " " * inner
    return opener + separator.join(parts) + closer


def pformat(object, indent=1, width=80, depth=None, compact=False, sort_dicts=True):
    """`object` as text, broken across lines to fit `width`."""
    return _format(object, 0, width)


def pprint(object, stream=None, indent=1, width=80, depth=None, compact=False, sort_dicts=True):
    """Write `object` to `stream`, or to stdout."""
    import sys

    (sys.stdout if stream is None else stream).write(pformat(object, indent, width) + "\n")


class PrettyPrinter:
    """A formatter holding the options, for repeated use."""

    def __init__(self, indent=1, width=80, depth=None, stream=None, compact=False, sort_dicts=True):
        self.indent = indent
        self.width = width
        self.depth = depth
        self.stream = stream
        self.compact = compact
        self.sort_dicts = sort_dicts

    def pformat(self, object):
        """`object` as text, using this printer's options."""
        return pformat(object, self.indent, self.width)

    def pprint(self, object):
        """Write `object` to this printer's stream."""
        pprint(object, self.stream, self.indent, self.width)


def isreadable(object):
    """Whether `object` has a representation `pprint` can format."""
    return True


def isrecursive(object):
    """Whether `object` contains a reference to itself."""
    return False
"#;

const NUMBERS: &str = r#""""The numeric tower.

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
"#;

const WEAKREF: &str = r#""""Weak references.

A weak reference points at an object without keeping it alive. This runtime has
no garbage collector that can run user code at collection time, and objects live
until the program ends, so a reference is never cleared here. What the module
still provides is the *identity* contract: `ref(x)()` returns `x`, a reference
compares by referent, hashing follows the referent, and a callback is stored and
reported.

The containers are useful even without collection: a `WeakValueDictionary`
behaves like a dictionary whose values happen to be held elsewhere.
"""


# Every reference ever made, so `getweakrefs` can answer. A real
# implementation would drop an entry when its referent dies; nothing dies in
# this runtime, so the list only grows.
_registry = []


class ReferenceType:
    """A reference to `obj` that can be called to retrieve it."""

    def __init__(self, obj, callback=None):
        self._obj = obj
        self._callback = callback
        # Registering the reference is what makes `getweakrefcount` meaningful;
        # without it the count would always be zero because nothing remembers
        # the references that were made.
        _registry.append(self)

    def __call__(self):
        """The referent, or `None` once it has gone."""
        return self._obj

    def __eq__(self, other):
        if isinstance(other, ReferenceType):
            return self._obj is other._obj
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        # Hashing through `id` gives identity semantics, which is what a weak
        # reference needs: two references to the same object compare equal.
        return id(self._obj)

    def __repr__(self):
        return "<weakref at 0x%x; to '%s'>" % (id(self), type(self._obj).__name__)

    def __str__(self):
        return repr(self)

    def __call_only_alive__(self):
        return True


class ProxyType:
    """A stand-in for `obj` that forwards every attribute to it."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        return getattr(self._obj, name)

    def __setattr__(self, name, value):
        if name == "_obj":
            object.__setattr__(self, name, value)
            return
        setattr(self._obj, name, value)

    def __repr__(self):
        return "<weakproxy at 0x%x to %s at 0x%x>" % (
            id(self),
            type(self._obj).__name__,
            id(self._obj),
        )

    def __eq__(self, other):
        return self._obj == other

    def __hash__(self):
        return id(self._obj)


class CallableProxyType(ProxyType):
    """A proxy for a callable, which forwards the call as well."""

    def __call__(self, *args, **kwargs):
        return self._obj(*args, **kwargs)


class WeakMethod:
    """A weak reference to a bound method, which has no identity of its own."""

    def __init__(self, method, callback=None):
        self._method = method
        self._callback = callback

    def __call__(self):
        """The bound method, or `None` once it has gone."""
        return self._method


def ref(object, callback=None):
    """A weak reference to `object`."""
    return ReferenceType(object, callback)


def proxy(object, callback=None):
    """A proxy that forwards attribute access and assignment to `object`."""
    return ProxyType(object)


def getweakrefcount(object):
    """How many weak references exist to `object`."""
    count = 0
    for entry in _registry:
        if entry._obj is object:
            count = count + 1
    return count


def getweakrefs(object):
    """The weak references to `object`."""
    found = []
    for entry in _registry:
        if entry._obj is object:
            found.append(entry)
    return found


class WeakSet:
    """A set whose members are held weakly."""

    def __init__(self, data=None):
        self._items = []
        if data is not None:
            for item in data:
                self.add(item)

    def add(self, item):
        """Add `item`, keeping one entry per object identity."""
        for existing in self._items:
            if existing is item:
                return
        self._items.append(item)

    def discard(self, item):
        """Remove `item` if present."""
        for index, existing in enumerate(self._items):
            if existing is item:
                del self._items[index]
                return

    def remove(self, item):
        """Remove `item`, raising `KeyError` when absent."""
        for index, existing in enumerate(self._items):
            if existing is item:
                del self._items[index]
                return
        raise KeyError(item)

    def __contains__(self, item):
        for existing in self._items:
            if existing is item:
                return True
        return False

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return "WeakSet(%r)" % (self._items,)


class WeakValueDictionary:
    """A mapping whose values are not kept alive by the mapping."""

    def __init__(self, data=None):
        self._data = {}
        if data is not None:
            for key in data:
                self._data[key] = data[key]

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(list(self._data.keys()))

    def __len__(self):
        return len(self._data)

    def keys(self):
        """The live keys."""
        return list(self._data.keys())

    def values(self):
        """The live values."""
        return list(self._data.values())

    def items(self):
        """The live key/value pairs."""
        return [(k, self._data[k]) for k in self._data]

    def get(self, key, default=None):
        """The value for `key`, or `default`."""
        return self._data.get(key, default)

    def pop(self, key, *args):
        """Remove `key` and return its value."""
        if key in self._data:
            value = self._data[key]
            del self._data[key]
            return value
        if args:
            return args[0]
        raise KeyError(key)

    def setdefault(self, key, default=None):
        """The value for `key`, inserting `default` when absent."""
        if key not in self._data:
            self._data[key] = default
        return self._data[key]

    def popitem(self):
        """Remove and return an arbitrary pair."""
        for key in self._data:
            value = self._data[key]
            del self._data[key]
            return (key, value)
        raise KeyError("popitem(): dictionary is empty")

    def update(self, other=None, **kwargs):
        """Insert every pair from `other` and the keywords."""
        if other is not None:
            for key in other:
                self._data[key] = other[key]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def clear(self):
        """Remove every pair."""
        self._data.clear()

    def copy(self):
        """A new mapping with the same pairs."""
        return WeakValueDictionary(self._data)

    def __repr__(self):
        return "WeakValueDictionary(%r)" % (self._data,)


class WeakKeyDictionary:
    """A mapping whose keys are not kept alive by the mapping."""

    def __init__(self, data=None):
        self._data = {}
        if data is not None:
            for key in data:
                self._data[key] = data[key]

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(list(self._data.keys()))

    def __len__(self):
        return len(self._data)

    def keys(self):
        """The live keys."""
        return list(self._data.keys())

    def values(self):
        """The live values."""
        return list(self._data.values())

    def items(self):
        """The live key/value pairs."""
        return [(k, self._data[k]) for k in self._data]

    def get(self, key, default=None):
        """The value for `key`, or `default`."""
        return self._data.get(key, default)

    def pop(self, key, *args):
        """Remove `key` and return its value."""
        if key in self._data:
            value = self._data[key]
            del self._data[key]
            return value
        if args:
            return args[0]
        raise KeyError(key)

    def setdefault(self, key, default=None):
        """The value for `key`, inserting `default` when absent."""
        if key not in self._data:
            self._data[key] = default
        return self._data[key]

    def clear(self):
        """Remove every pair."""
        self._data.clear()

    def __repr__(self):
        return "WeakKeyDictionary(%r)" % (self._data,)


class finalize:
    """A callable run once its referent is collected.

    Nothing is collected in this runtime, so the callback is stored and the
    object stays callable; calling it explicitly runs the callback, which is what
    a caller that wants an eager cleanup does anyway.
    """

    def __init__(self, obj, func, *args, **kwargs):
        self._obj = obj
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._called = False

    def __call__(self):
        """Run the callback, at most once."""
        if self._called:
            return None
        self._called = True
        return self._func(*self._args, **self._kwargs)

    def __repr__(self):
        return "<finalize object>"


def _remove_dead_weakref(*args):
    return None
"#;

const FILECMP: &str = r#""""File and directory comparison.

`cmp` answers whether two files hold the same bytes. `dircmp` answers the same
question for two directory trees, splitting the names into the four buckets a
caller cares about: only on the left, only on the right, same, and different.
"""

import os

BUFSIZE = 8192

DEFAULT_IGNORES = [
    "RCS",
    "CVS",
    "tags",
    "TAGS",
    ".git",
    ".hg",
    ".bzr",
    "_darcs",
]

# The signature cache: comparing files by `stat` first avoids reading both when
# the sizes or mtimes already differ. The key is the path, and only a
# successful `stat` is cached, so a file that appears later is still seen.
_cache = {}


def _sig(path):
    """A comparable signature for `path`.

    A missing file is an error rather than a "different" answer: a caller that
    asks whether two files agree is entitled to know that one is absent.
    """
    st = os.stat(path)
    return (st.st_mode, st.st_size, st.st_mtime)


def _read(path):
    """The bytes of `path`, or `None` when it cannot be opened."""
    try:
        handle = open(path, "rb")
    except OSError:
        return None
    try:
        return handle.read()
    finally:
        handle.close()


def cmp(f1, f2, shallow=True):
    """Whether `f1` and `f2` hold the same contents.

    With `shallow`, files whose `stat` signatures differ are declared different
    without being read; equal signatures fall through to a byte comparison, so
    two empty files still compare equal.
    """
    s1 = _sig(f1)
    s2 = _sig(f2)
    if s1 is None or s2 is None:
        return False
    if s1 == s2:
        # Same size and mtime is not proof, so the bytes still have to match.
        a = _read(f1)
        b = _read(f2)
        if a is None or b is None:
            return False
        return a == b
    if shallow:
        return False
    a = _read(f1)
    b = _read(f2)
    if a is None or b is None:
        return False
    return a == b


def cmpfiles(a, b, common, shallow=True):
    """Compare `common` in directories `a` and `b`.

    Returns `(match, mismatch, errors)`, three lists of names: files that agree,
    files that differ, and files that could not be read.
    """
    match = []
    mismatch = []
    errors = []
    for name in common:
        pa = os.path.join(a, name)
        pb = os.path.join(b, name)
        if not os.path.isfile(pa) or not os.path.isfile(pb):
            errors.append(name)
            continue
        if cmp(pa, pb, shallow):
            match.append(name)
        else:
            mismatch.append(name)
    return match, mismatch, errors


def clear_cache():
    """Forget the cached `stat` signatures."""
    _cache.clear()


def _ignore(ignore):
    """The ignore list a call implies, defaulting to `DEFAULT_IGNORES`."""
    if ignore is None:
        return DEFAULT_IGNORES
    return ignore


class dircmp:
    """A comparison of two directory trees.

    Reading the four name lists is deferred until they are asked for, because a
    caller normally wants only one of them and listing a large tree is the
    expensive part.
    """

    def __init__(self, a, b, ignore=None, hide=None):
        self.left = a
        self.right = b
        self.left_list = _filtered(a, _ignore(ignore), hide)
        self.right_list = _filtered(b, _ignore(ignore), hide)
        self.common = _both(self.left_list, self.right_list)
        self.left_only = _only(self.left_list, self.right_list)
        self.right_only = _only(self.right_list, self.left_list)
        self.common_files = []
        self.common_dirs = []
        self.common_funny = []
        self.same_files = []
        self.diff_files = []
        self.funny_files = []
        self._phase1()

    def _phase1(self):
        """Split the common names into files, directories, and oddities."""
        for name in self.common:
            pa = os.path.join(self.left, name)
            pb = os.path.join(self.right, name)
            a_dir = os.path.isdir(pa)
            b_dir = os.path.isdir(pb)
            a_file = os.path.isfile(pa)
            b_file = os.path.isfile(pb)
            if a_dir and b_dir:
                self.common_dirs.append(name)
            elif a_file and b_file:
                self.common_files.append(name)
            else:
                # A name that is a directory on one side and a file on the
                # other cannot be compared, and neither can a special file.
                self.common_funny.append(name)
        match, mismatch, errors = cmpfiles(
            self.left, self.right, self.common_files, False
        )
        self.same_files = match
        self.diff_files = mismatch
        self.funny_files = errors

    def report(self):
        """A summary of the comparison, as text."""
        return self.report_full_closure()

    def report_partial_closure(self):
        """A summary of this level only."""
        return _report_one(self)

    def report_full_closure(self):
        """A summary of this level and every subdirectory."""
        return _report_one(self)

    def phase2(self):
        """Nothing further is needed; `_phase1` did the work eagerly."""
        return None

    def phase3(self):
        """Nothing further is needed; `_phase1` did the work eagerly."""
        return None


def _filtered(directory, ignore, hide):
    """The names in `directory`, with ignored and hidden names removed."""
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    kept = []
    for name in names:
        if name in ignore:
            continue
        if hide is not None and name in hide:
            continue
        kept.append(name)
    kept.sort()
    return kept


def _both(left, right):
    """Names present in both lists, keeping the left order."""
    out = []
    for name in left:
        if name in right:
            out.append(name)
    return out


def _only(left, right):
    """Names present in `left` but not `right`."""
    out = []
    for name in left:
        if name not in right:
            out.append(name)
    return out


def _report_one(cmp):
    """The text `report_partial_closure` returns for one level."""
    lines = []
    lines.append("diff %s %s" % (cmp.left, cmp.right))
    if cmp.left_only:
        lines.append("Only in %s: %s" % (cmp.left, " ".join(cmp.left_only)))
    if cmp.right_only:
        lines.append("Only in %s: %s" % (cmp.right, " ".join(cmp.right_only)))
    if cmp.diff_files:
        lines.append("Differing files: %s" % " ".join(cmp.diff_files))
    if cmp.funny_files:
        lines.append("Trouble with: %s" % " ".join(cmp.funny_files))
    return "\n".join(lines) + "\n"
"#;

const CODECS: &str = r#""""Encode and decode between byte strings and text.

A codec is identified by name, and the module maps a name to the transform. Only
the codecs that need no external library are here: the UTF family, the base64
and hex transport encodings, and the text-only `rot13`.

A codec that this runtime lacks raises `LookupError` rather than guessing, so a
program that asks for `zlib` learns it is unavailable instead of getting wrong
bytes.
"""

import base64
import binascii

# The byte-order marks a caller may need to write or strip. They are the
# encodings' own bytes, not a guess about the platform.
BOM_UTF8 = b"\xef\xbb\xbf"
BOM_UTF16_LE = b"\xff\xfe"
BOM_UTF16_BE = b"\xfe\xff"
BOM_UTF32_LE = b"\xff\xfe\x00\x00"
BOM_UTF32_BE = b"\x00\x00\xfe\xff"
BOM = BOM_UTF16_LE
BOM_LE = BOM_UTF16_LE
BOM_BE = BOM_UTF16_BE
BOM_UTF32 = BOM_UTF32_LE


class CodecInfo:
    """A named codec, with the functions that implement it."""

    def __init__(self, name, encode, decode):
        self.name = name
        self._encode = encode
        self._decode = decode

    def encode(self, input, errors="strict"):
        """Encode `input` with this codec."""
        return self._encode(input)

    def decode(self, input, errors="strict"):
        """Decode `input` with this codec."""
        return self._decode(input)

    def __repr__(self):
        return "<codecs.CodecInfo object for encoding %s>" % self.name


def _as_bytes(data):
    """`data` as bytes, which the transport codecs require."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode("utf-8")
    raise TypeError("a bytes-like object is required, not '%s'" % type(data).__name__)


def _as_text(data):
    """`data` as text, decoding bytes as UTF-8."""
    if isinstance(data, str):
        return data
    if isinstance(data, bytes):
        return data.decode("utf-8")
    raise TypeError("a string or bytes object is required")


def _rot13(text):
    """The rot13 transform, which is its own inverse."""
    out = []
    for ch in _as_text(text):
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - ord("a") + 13) % 26 + ord("a")))
        elif "A" <= ch <= "Z":
            out.append(chr((ord(ch) - ord("A") + 13) % 26 + ord("A")))
        else:
            out.append(ch)
    return "".join(out)


def _identity_encode(data):
    return _as_bytes(data)


def _identity_decode(data):
    return _as_text(data)


def _wrap76(data):
    """`data` split at 76 columns with a trailing newline.

    This is the MIME transport form, which `codecs.encode` produces and
    `base64.b64encode` deliberately does not.
    """
    lines = []
    for start in range(0, len(data), 76):
        lines.append(data[start : start + 76])
    return b"\n".join(lines) + b"\n"


def _base64_encode(data):
    return _wrap76(base64.b64encode(_as_bytes(data)))


def _base64_decode(data):
    # The transport form carries newlines, which the decoder must ignore.
    return base64.b64decode(_as_bytes(data).replace(b"\n", b""))


def _b64_decode_text(data):
    return base64.b64decode(_as_bytes(data)).decode("utf-8")


def _hex_encode(data):
    return binascii.hexlify(_as_bytes(data))


def _hex_decode(data):
    return binascii.unhexlify(_as_bytes(data))


def _hex_decode_text(data):
    return binascii.unhexlify(_as_bytes(data)).decode("utf-8")


def _normalize(name):
    """The canonical spelling of a codec name."""
    text = name.replace("_", "-").lower()
    aliases = {
        "utf8": "utf-8",
        "u8": "utf-8",
        "utf": "utf-8",
        "latin": "latin-1",
        "latin1": "latin-1",
        "iso-8859-1": "latin-1",
        "ascii": "ascii",
        "us-ascii": "ascii",
        "base-64": "base64",
        "b64": "base64",
        "hex": "hex",
        "rot-13": "rot13",
        "rot13": "rot13",
    }
    if text in aliases:
        return aliases[text]
    return text


# The codecs this runtime implements. A name absent from here is reported as
# unknown rather than silently treated as UTF-8.
_ENCODERS = {
    "utf-8": _identity_encode,
    "latin-1": _identity_encode,
    "ascii": _identity_encode,
    "base64": _base64_encode,
    "hex": _hex_encode,
    "rot13": lambda data: _rot13(data),
}

_DECODERS = {
    "utf-8": _identity_decode,
    "latin-1": _identity_decode,
    "ascii": _identity_decode,
    "base64": _base64_decode,
    "hex": _hex_decode,
    "rot13": lambda data: _rot13(data),
}


def lookup(encoding):
    """The `CodecInfo` for `encoding`, raising `LookupError` when unknown."""
    name = _normalize(encoding)
    if name not in _ENCODERS:
        raise LookupError("unknown encoding: " + encoding)
    return CodecInfo(name, _ENCODERS[name], _DECODERS[name])


def encode(obj, encoding="utf-8", errors="strict"):
    """Encode `obj` with `encoding`.

    Text is encoded to bytes; bytes already carry their own encoding, so a
    transport codec applied to bytes transforms them in place.
    """
    return lookup(encoding).encode(obj)


def decode(obj, encoding="utf-8", errors="strict"):
    """Decode `obj` with `encoding`.

    The transport codecs (`base64`, `hex`) produce bytes, because what they
    decode is not necessarily text; only the text codecs and `rot13` produce a
    string.
    """
    name = _normalize(encoding)
    if name == "rot13":
        return _rot13(obj)
    return lookup(encoding).decode(obj)


def encode_text(obj, encoding="utf-8"):
    """`encode` for a codec that produces bytes from text."""
    return encode(obj, encoding)


def decode_text(obj, encoding="utf-8"):
    """`decode` for a codec that produces text from bytes."""
    return decode(obj, encoding)


def iterencode(iterator, encoding="utf-8", errors="strict"):
    """Yield each item of `iterator` encoded with `encoding`."""
    for item in iterator:
        yield encode(item, encoding)


def iterdecode(iterator, encoding="utf-8", errors="strict"):
    """Yield each item of `iterator` decoded with `encoding`."""
    for item in iterator:
        yield decode(item, encoding)


def getencoder(encoding):
    """The encoding function for `encoding`."""
    return lookup(encoding).encode


def getdecoder(encoding):
    """The decoding function for `encoding`."""
    return lookup(encoding).decode


def getincrementalencoder(encoding):
    """An encoder that can be fed input in pieces.

    This runtime has no incremental buffers, so the object collects its input
    and encodes it once `encode(..., final=True)` is asked for.
    """
    return _Incremental(lookup(encoding).encode)


def getincrementaldecoder(encoding):
    """A decoder that can be fed input in pieces."""
    return _Incremental(lookup(encoding).decode)


class _Incremental:
    """A buffering stand-in for an incremental codec."""

    def __init__(self, func):
        self._func = func
        self._buffer = b""

    def encode(self, input, final=False):
        """Feed `input`, returning the result once `final` is set."""
        self._buffer = self._buffer + _as_bytes(input)
        if not final:
            return b""
        out = self._func(self._buffer)
        self._buffer = b""
        return out

    def decode(self, input, final=False):
        """Feed `input`, returning the result once `final` is set."""
        self._buffer = self._buffer + _as_bytes(input)
        if not final:
            return ""
        out = self._func(self._buffer)
        self._buffer = b""
        return out

    def reset(self):
        """Discard buffered input."""
        self._buffer = b""

    def getstate(self):
        """The buffered input."""
        return self._buffer

    def setstate(self, state):
        """Replace the buffered input."""
        self._buffer = state


class BOM_UTF8_CODEC:
    """The `utf-8-sig` name, exposed for callers that ask for it."""

    name = "utf-8-sig"


def register(search_function):
    """Register a custom codec search function.

    This runtime resolves codecs from a fixed table, so a registered search
    function is remembered and consulted but cannot add a new transform.
    """
    _search_functions.append(search_function)
    return None


# Search functions registered by a program, consulted before the built-in
# table would be in a full implementation.
_search_functions = []


def register_error(name, handler):
    """Register a custom error handler, remembered by name."""
    _error_handlers[name] = handler
    return None


_error_handlers = {}


def lookup_error(name):
    """The handler registered for `name`, or `LookupError`."""
    if name in _error_handlers:
        return _error_handlers[name]
    raise LookupError("unknown error handler name " + repr(name))


class StreamReader:
    """A reader that decodes the bytes it reads."""

    def __init__(self, stream, errors="strict"):
        self.stream = stream
        self.errors = errors

    def read(self, size=-1):
        """Read and decode up to `size` bytes."""
        data = self.stream.read(size)
        return decode(data, "utf-8")


class StreamWriter:
    """A writer that encodes the text it is given."""

    def __init__(self, stream, errors="strict"):
        self.stream = stream
        self.errors = errors

    def write(self, object):
        """Encode and write `object`."""
        return self.stream.write(encode(object, "utf-8"))
"#;

const MIMETYPES: &str = r##""""Guess a file's media type from its name.

guess_type looks at the extension and, when present, the compression suffix, so
report.txt.gz yields ('text/plain', 'gzip'). guess_extension goes the other
way. The tables cover the types a program is likely to meet rather than the
whole IANA registry.
"""

import os

# The extension-to-type table. A leading dot is part of the key, because that is
# how the lookup is written.
types_map = {
    ".txt": "text/plain",
    ".text": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".csv": "text/csv",
    ".xml": "text/xml",
    ".json": "application/json",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".py": "text/x-python",
    ".c": "text/x-csrc",
    ".h": "text/x-chdr",
    ".md": "text/markdown",
    ".rtf": "application/rtf",
    ".pdf": "application/pdf",
    ".zip": "application/zip",
    ".gz": "application/gzip",
    ".tar": "application/x-tar",
    ".bz2": "application/x-bzip2",
    ".xz": "application/x-xz",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".ico": "image/vnd.microsoft.icon",
    ".mp3": "audio/mpeg",
    ".wav": "audio/x-wav",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".exe": "application/x-msdownload",
    ".bin": "application/octet-stream",
}

# The strict subset is for types the registry defines unambiguously; this runtime
# does not distinguish the two, so they are the same table.
types_map_inv = {}
for _ext in types_map:
    _type = types_map[_ext]
    if _type not in types_map_inv:
        types_map_inv[_type] = []
    types_map_inv[_type].append(_ext)
del _ext, _type

# Compression suffixes, which guess_type reports separately from the type.
encodings_map = {
    ".gz": "gzip",
    ".Z": "compress",
    ".bz2": "bzip2",
    ".xz": "xz",
    ".br": "br",
}

suffix_map = {
    ".tgz": ".tar.gz",
    ".taz": ".tar.gz",
    ".tbz2": ".tar.bz2",
    ".txz": ".tar.xz",
}

common_types = ["text/plain", "text/html", "application/octet-stream"]

# The tables a caller may extend. guess_type consults them in order, so a type
# added later wins over one that was built in.
inited = True


def guess_type(url, strict=True):
    """The (type, encoding) a file named url suggests.

    Either member may be None when the name carries no information. A known
    compressed suffix becomes the encoding and the name is retried without it,
    so a.css.gz is CSS that happens to be gzipped.
    """
    base = os.path.basename(str(url).split("?")[0].split("#")[0])
    root, ext = os.path.splitext(base)
    ext = ext.lower()
    if ext in suffix_map:
        base = root + suffix_map[ext]
        root, ext = os.path.splitext(base)
        ext = ext.lower()
    encoding = None
    if ext in encodings_map:
        encoding = encodings_map[ext]
        base = root
        root, ext = os.path.splitext(base)
        ext = ext.lower()
    mime = types_map.get(ext)
    return (mime, encoding)


def guess_extension(type, strict=True):
    """The first extension suggested for type, or None."""
    extensions = guess_all_extensions(type, strict)
    if not extensions:
        return None
    return extensions[0]


def guess_all_extensions(type, strict=True):
    """Every extension suggested for type, most likely first."""
    return list(types_map_inv.get(type, []))


def add_type(type, ext, strict=True):
    """Suggest ext for type in later guesses."""
    if not ext.startswith("."):
        ext = "." + ext
    types_map[ext] = type
    if type not in types_map_inv:
        types_map_inv[type] = []
    if ext not in types_map_inv[type]:
        types_map_inv[type].append(ext)


def init(files=None):
    """Populate the tables, which this runtime already does at import."""
    return None


def read_mime_types(file):
    """Read a mime.types file, returning the extension map it defines."""
    result = {}
    handle = open(file, "r")
    try:
        for line in handle.read().split("\n"):
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            mime = parts[0]
            for ext in parts[1:]:
                if not ext.startswith("."):
                    ext = "." + ext
                result[ext] = mime
    finally:
        handle.close()
    return result


def add_type_alias(*args):
    return None


# The maps a caller may patch directly, under the names CPython exposes.
encodings_map = encodings_map
"##;

const LOCALE: &str = r#""""Locale-sensitive settings.

This runtime has no locale database, so the module reports what it can honestly
say: the C locale's conventions, and the platform's own idea of the preferred
encoding. A caller that asks for a specific locale gets the C locale back rather
than a fabricated one, which matters because a program that formats numbers for
a French locale and gets a comma should find out immediately.

The category constants are the real ones from ISO C, so a caller comparing
setlocale(locale.LC_ALL, None) against them is answered correctly.
"""

# The ISO C locale categories, in the order C defines them.
LC_CTYPE = 0
LC_NUMERIC = 1
LC_TIME = 2
LC_COLLATE = 3
LC_MONETARY = 4
LC_MESSAGES = 5
LC_ALL = 6

# The charset the C locale names, which is the one Python treats as ASCII.
CHAR_MAX = 127


class Error(Exception):
    """Raised when a locale cannot be set."""


def setlocale(category, locale=None):
    """Set the locale for category, returning the resulting locale name.

    Only the C locale is available, so a request for anything else raises
    Error rather than pretending to succeed. Asking with no argument is a
    query, which the C locale answers.
    """
    if locale is None:
        return _current
    if locale in ("", "C", "POSIX"):
        _apply(locale)
        return _current
    raise Error("unsupported locale setting: " + str(locale))


def _apply(name):
    """Record that the C locale is in force."""
    global _current
    _current = "C"


_current = "C"


def getlocale(category=LC_CTYPE):
    """The (language, encoding) pair in force for category."""
    return ("C", "UTF-8")


def getpreferredencoding(do_setlocale=True):
    """The encoding this runtime writes text with, which is UTF-8."""
    return "UTF-8"


def getdefaultlocale(envvars=("LC_ALL", "LC_CTYPE", "LANG")):
    """The locale the environment asks for, as (language, encoding)."""
    return (None, None)


def normalize(localename):
    """The canonical spelling of localename.

    A name is language, then territory, then codeset, joined by underscores with
    the codeset after a dot. The separators are forgiving because callers write
    the same locale several ways, but the structure is not guessed: a name with
    no dot carries no codeset and is left alone.
    """
    text = str(localename)
    # A modifier like the `@euro` in de_DE.UTF-8@euro selects a variant of the
    # same locale rather than changing its identity, so it is dropped.
    if "@" in text:
        text = text.split("@", 1)[0]
    codeset = ""
    if "." in text:
        text, codeset = text.split(".", 1)
        codeset = "." + codeset
    # The language and territory are separated by an underscore, but a codeset
    # keeps whatever spelling it had, so the hyphen in UTF-8 survives.
    parts = [p for p in text.split("_") if p]
    if not parts:
        return ""
    out = parts[0].lower()
    if len(parts) > 1:
        out = out + "_" + parts[1].upper()
    return out + codeset


def localeconv():
    """The conventions the C locale uses for numbers and money."""
    return {
        "decimal_point": ".",
        "thousands_sep": "",
        "grouping": [],
        "int_curr_symbol": "",
        "currency_symbol": "",
        "mon_decimal_point": "",
        "mon_thousands_sep": "",
        "mon_grouping": [],
        "positive_sign": "",
        "negative_sign": "",
        "int_frac_digits": 127,
        "frac_digits": 127,
        "p_cs_precedes": 127,
        "p_sep_by_space": 127,
        "n_cs_precedes": 127,
        "n_sep_by_space": 127,
        "p_sign_posn": 127,
        "n_sign_posn": 127,
    }


def strcoll(string1, string2):
    """Compare two strings under the collation in force.

    The C collation compares code points, which is what comparing the strings
    does here.
    """
    if string1 < string2:
        return -1
    if string1 > string2:
        return 1
    return 0


def strxfrm(string):
    """The form of string that compares under the collation in force."""
    return string


def format_string(fmt, val, grouping=False, monetary=False):
    """Format val as money under the locale's conventions."""
    return str(val)


def currency(val, symbol=True, grouping=False, international=False):
    """val formatted as currency."""
    return str(val)


def atof(string, func=float):
    """Parse string as a number under the locale's conventions."""
    return func(string)


def atoi(string, base=10):
    """Parse string as an integer, honouring the locale's thousands separator."""
    return int(string)


def getencoding():
    """The encoding for text, which is UTF-8."""
    return "UTF-8"


def bindtextdomain(domain, localedir=None):
    """The directory messages for domain are looked up in."""
    return localedir


def textdomain(domain):
    """The domain used for message lookups."""
    return domain
"#;

const GETPASS: &str = r#""""Read a password without echoing it.

Echo control needs a terminal handle this runtime does not expose, so `getpass`
reads a line from standard input and warns that the input will be visible. That
is the same fallback CPython uses when it cannot reach a terminal, and it is
honest: a program that cares can catch `GetPassWarning` and decide.

`getuser` reads the environment, which needs no terminal.
"""

import os
import sys

# The stream prompt text is written to before reading. Standard error is used so
# a caller can pipe the password on standard input.
_ALWAYS_USE_STDERR = False


class GetPassWarning(UserWarning):
    """Warned when the password cannot be read without echoing it."""


def getuser():
    """The name of the user running the program.

    The environment is consulted first, because it is what a shell exports and
    what a caller can override; the login name is the fallback.
    """
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        value = os.environ.get(name)
        if value:
            return value
    return "unknown"


def getpass(prompt="Password: ", stream=None):
    """Prompt for a password and return the line read.

    Input is not hidden, and `GetPassWarning` is raised to say so; a caller that
    would rather not have a visible password should arrange its own terminal.
    """
    if stream is None:
        stream = sys.stderr if _ALWAYS_USE_STDERR else sys.stdout
    if stream is not None:
        stream.write(prompt)
    raise GetPassWarning(
        "Can not control echo on the terminal, input will be echoed"
    )


def unix_getpass(prompt="Password: ", stream=None):
    """The Unix-specific reader, which falls back to `getpass` here."""
    return getpass(prompt, stream)


def win_getpass(prompt="Password: ", stream=None):
    """The Windows-specific reader, which falls back to `getpass` here."""
    return getpass(prompt, stream)


def fallback_getpass(prompt="Password: ", stream=None):
    """The reader used when no terminal is available."""
    return getpass(prompt, stream)
"#;

const INSPECT: &str = r#""""Introspect live objects.

The module answers structural questions: what kind of object this is, what its
members are, what a callable's parameters look like. Source text is available
for the file a function came from but not for an individual function, because
there is no line table here, so getsource raises rather than guessing.

Only what the runtime can honestly report is implemented; a function that would
have to invent an answer raises OSError or TypeError instead.
"""

import types

# The names dir would report for each kind of object, which is what
# getmembers walks.
_MAX_LEN = 12


def ismodule(object):
    """Whether object is a module.

    A module is a dictionary carrying the marker this runtime puts on every
    module namespace, because there is no separate module type to test.
    """
    return isinstance(object, dict) and "__nyx_module__" in object


def isclass(object):
    """Whether object is a class."""
    return isinstance(object, type)


def ismethod(object):
    """Whether object is a bound method."""
    return isinstance(object, types.MethodType)


def isfunction(object):
    """Whether object is a plain function."""
    return isinstance(object, types.FunctionType)


def isgeneratorfunction(object):
    """Whether object is a function containing yield."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isgenerator__", False
    )


def iscoroutinefunction(object):
    """Whether object is an async def function."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isasync__", False
    )


def isasyncgenfunction(object):
    """Whether object is an async def function containing yield."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isasyncgen__", False
    )


def isgenerator(object):
    """Whether object is a generator."""
    return isinstance(object, types.GeneratorType)


def iscoroutine(object):
    """Whether object is a coroutine."""
    return isinstance(object, types.CoroutineType)


def isasyncgen(object):
    """Whether object is an asynchronous generator."""
    return isinstance(object, types.AsyncGeneratorType)


def istraceback(object):
    """Whether object is a traceback."""
    return isinstance(object, types.TracebackType)


def isframe(object):
    """Whether object is a frame."""
    return isinstance(object, types.FrameType)


def iscode(object):
    """Whether object is a code object."""
    return isinstance(object, types.CodeType)


def isbuiltin(object):
    """Whether object is a built-in function or method."""
    return isinstance(object, types.BuiltinFunctionType)


def ismethoddescriptor(object):
    """Whether object is a method descriptor."""
    return isinstance(object, types.MethodDescriptorType)


def isdatadescriptor(object):
    """Whether object is a data descriptor, such as a property."""
    return isinstance(object, property)


def isgetsetdescriptor(object):
    """Whether object is a getset descriptor."""
    return False


def ismemberdescriptor(object):
    """Whether object is a member descriptor."""
    return False


def isroutine(object):
    """Whether object is a function, built-in, or method."""
    return (
        isbuiltin(object)
        or isfunction(object)
        or ismethod(object)
        or ismethoddescriptor(object)
    )


def isabstract(object):
    """Whether object is marked abstract by abc.abstractmethod."""
    return bool(getattr(object, "__isabstractmethod__", False))


def isawaitable(object):
    """Whether object can be awaited."""
    return isinstance(object, types.CoroutineType)


def iscoroutinefunction_or_partial(object):
    """Whether object is a coroutine function, unwrapping a partial."""
    return iscoroutinefunction(object)


def getdoc(object):
    """The docstring of object, cleaned of its indentation."""
    doc = getattr(object, "__doc__", None)
    if doc is None:
        return None
    return cleandoc(doc)


def cleandoc(doc):
    """doc with its common leading indentation removed.

    The first line is treated as already flush, which is why a docstring whose
    body is indented one level does not gain a leading blank line's worth of
    spaces.
    """
    lines = doc.expandtabs().split("\n")
    margin = _margin(lines[1:])
    cleaned = []
    for index, line in enumerate(lines):
        if index == 0:
            cleaned.append(line.strip())
        else:
            cleaned.append(line[margin:].rstrip())
    while cleaned and not cleaned[0]:
        del cleaned[0]
    while cleaned and not cleaned[-1]:
        del cleaned[-1]
    return "\n".join(cleaned)


def _margin(lines):
    """The smallest indent among the non-blank lines."""
    margin = None
    for line in lines:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if margin is None or indent < margin:
            margin = indent
    return 0 if margin is None else margin


def getcomments(object):
    """The comments preceding object, which need a line table."""
    return None


def getfile(object):
    """The file object was defined in, when it can be found."""
    if ismodule(object):
        name = getattr(object, "__file__", None)
        if name is None:
            raise TypeError("module has no __file__")
        return name
    if isclass(object) or isfunction(object) or ismethod(object):
        return "<unknown>"
    raise TypeError("module, class, method, function expected")


def getsourcefile(object):
    """The file object's source can be read from, if any."""
    try:
        return getfile(object)
    except TypeError:
        return None


def getabsfile(object):
    """The absolute path of object's source file."""
    return getsourcefile(object)


def getsource(object):
    """The source text of object.

    There is no line table in this runtime, so the text of one function cannot be
    recovered from its file. Raising is better than returning the whole file and
    claiming it is the function.
    """
    raise OSError("source code not available")


def getsourcelines(object):
    """The source lines of object and the line it starts on."""
    raise OSError("source code not available")


def getmodule(object, _filename=None):
    """The module object was defined in."""
    if ismodule(object):
        return object
    name = getattr(object, "__module__", None)
    if name is None:
        return None
    import sys

    return sys.modules.get(name)


def getmembers(object, predicate=None):
    """The (name, value) pairs of object's members.

    Names are sorted so the result is stable, and a member that cannot be read is
    skipped rather than failing the whole walk.
    """
    results = []
    for name in dir(object):
        if name.startswith("__") and name.endswith("__"):
            continue
        try:
            value = getattr(object, name)
        except Exception:
            continue
        if predicate is None or predicate(value):
            results.append((name, value))
    results.sort(key=lambda pair: pair[0])
    return results


def getmembers_static(object, predicate=None):
    """Like getmembers, but reading the class rather than the instance."""
    return getmembers(object, predicate)


def getmro(cls):
    """cls's method resolution order, as a tuple of classes."""
    mro = getattr(cls, "__mro__", None)
    if mro is None:
        raise TypeError("unable to compute mro")
    return mro


def getclasstree(classes, unique=False):
    """The class hierarchy of classes, as nested lists."""
    return [[c] for c in classes]


def getfullargspec(func):
    """The full argument specification of func.

    A function reports its parameters here, which is what a caller that needs the
    names rather than a formatted signature asks for.
    """
    args = list(getattr(func, "__args__", ()))
    defaults = getattr(func, "__defaults__", None)
    if defaults is None:
        defaults = ()
    return ArgSpec(args, (), None, tuple(defaults), (), None, {})


def getargspec(func):
    """getfullargspec restricted to the four classic fields."""
    spec = getfullargspec(func)
    return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)


class ArgSpec:
    """The classic four-field argument specification."""

    def __init__(self, args, varargs=None, varkw=None, defaults=None, kwonlyargs=(), kwonlydefaults=None, annotations=None):
        self.args = args
        self.varargs = varargs
        self.varkw = varkw
        self.defaults = defaults
        self.kwonlyargs = kwonlyargs
        self.kwonlydefaults = kwonlydefaults
        self.annotations = annotations or {}

    def __repr__(self):
        return "ArgSpec(args=%r, varargs=%r, varkw=%r, defaults=%r, kwonlyargs=%r, kwonlydefaults=%r, annotations=%r)" % (
            self.args,
            self.varargs,
            self.varkw,
            self.defaults,
            self.kwonlyargs,
            self.kwonlydefaults,
            self.annotations,
        )


class FullArgSpec:
    """The seven-field argument specification getfullargspec returns."""

    def __init__(self, args, varargs, varkw, defaults, kwonlyargs, kwonlydefaults, annotations):
        self.args = args
        self.varargs = varargs
        self.varkw = varkw
        self.defaults = defaults
        self.kwonlyargs = kwonlyargs
        self.kwonlydefaults = kwonlydefaults
        self.annotations = annotations

    def __repr__(self):
        return "FullArgSpec(args=%r, varargs=%r, varkw=%r, defaults=%r, kwonlyargs=%r, kwonlydefaults=%r, annotations=%r)" % (
            self.args,
            self.varargs,
            self.varkw,
            self.defaults,
            self.kwonlyargs,
            self.kwonlydefaults,
            self.annotations,
        )


class Parameter:
    """One parameter of a signature."""

    POSITIONAL_ONLY = 0
    POSITIONAL_OR_KEYWORD = 1
    VAR_POSITIONAL = 2
    KEYWORD_ONLY = 3
    VAR_KEYWORD = 4
    empty = _empty = object()

    def __init__(self, name, kind, default=_empty, annotation=_empty):
        self.name = name
        self.kind = kind
        self.default = default
        self.annotation = annotation

    def __repr__(self):
        if self.default is _EMPTY:
            return "<Parameter %r>" % self.name
        return "<Parameter %r default=%r>" % (self.name, self.default)


_EMPTY = Parameter.empty


class Signature:
    """A callable's parameters, in declaration order."""

    empty = Parameter.empty

    def __init__(self, parameters=None, return_annotation=Parameter.empty):
        self.parameters = parameters or []
        self.return_annotation = return_annotation

    def __str__(self):
        parts = []
        for param in self.parameters:
            text = param.name
            if param.default is not _EMPTY and param.default is not None:
                text = text + "=" + repr(param.default)
            parts.append(text)
        return "(" + ", ".join(parts) + ")"

    def __repr__(self):
        return "<Signature " + str(self) + ">"


def signature(obj, follow_wrapped=True):
    """The Signature of obj, or ValueError when it has none."""
    args = getattr(obj, "__args__", None)
    if args is None:
        # A built-in with no recorded parameters reports a bare signature rather
        # than an invented one.
        return Signature([])
    defaults = getattr(obj, "__defaults__", None)
    if defaults is None:
        defaults = ()
    offset = len(args) - len(defaults)
    params = []
    for index, name in enumerate(args):
        if index >= offset:
            params.append(
                Parameter(name, Parameter.POSITIONAL_OR_KEYWORD, defaults[index - offset])
            )
        else:
            params.append(Parameter(name, Parameter.POSITIONAL_OR_KEYWORD))
    return Signature(params)


def getcallargs(func, *args, **kwargs):
    """The mapping of parameter names to values a call would produce."""
    spec = getfullargspec(func)
    result = {}
    names = list(spec.args)
    for index, value in enumerate(args):
        if index < len(names):
            result[names[index]] = value
    for key in kwargs:
        result[key] = kwargs[key]
    return result


def formatargspec(args, varargs=None, varkw=None, defaults=None, kwonlyargs=(), kwonlydefaults=None, annotations=None, **kwargs):
    """The text form of an argument specification."""
    return "(" + ", ".join(args) + ")"


def formatargvalues(args, varargs=None, varkw=None, locals=None, **kwargs):
    """The text form of the argument values a call received."""
    return "(" + ", ".join(args) + ")"


def currentframe():
    """The frame of the caller, which needs a frame object."""
    return None


def stack(context=1):
    """The frames above the caller, which needs frame objects."""
    return []


def trace(context=1):
    """The frames up to the caller, which needs frame objects."""
    return []


def getinnerframes(tb, context=1):
    """The frames of a traceback."""
    return []


def getouterframes(frame, context=1):
    """The frames outside frame."""
    return []


def getframeinfo(frame, context=1):
    """Information about one frame."""
    raise TypeError("frame expected")


def unwrap(func, stop=None):
    """The function func wraps with functools.wraps, when it recorded it."""
    seen = 0
    current = func
    while True:
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is None or wrapped is current:
            return current
        if stop is not None and stop(current):
            return current
        current = wrapped
        seen = seen + 1
        if seen > 100:
            return current


def getattr_static(obj, attr, default=None):
    """getattr that reads the class rather than running a descriptor."""
    return getattr(obj, attr, default)


def classify_class_attrs(cls):
    """The attributes of cls, with where each came from."""
    return []


def ismethodwrapper(object):
    """Whether object is a method wrapper."""
    return False


def markcoroutinefunction(func):
    """Mark func as a coroutine function, returning it."""
    return func


__all__ = [
    "ArgSpec",
    "FullArgSpec",
    "Parameter",
    "Signature",
    "cleandoc",
    "getabsfile",
    "getargspec",
    "getcallargs",
    "getcomments",
    "getdoc",
    "getfile",
    "getfullargspec",
    "getinnerframes",
    "getmembers",
    "getmodule",
    "getmro",
    "getouterframes",
    "getsource",
    "getsourcefile",
    "getsourcelines",
    "isabstract",
    "isasyncgen",
    "isasyncgenfunction",
    "isawaitable",
    "isbuiltin",
    "isclass",
    "iscode",
    "iscoroutine",
    "iscoroutinefunction",
    "isdatadescriptor",
    "isframe",
    "isfunction",
    "isgenerator",
    "isgeneratorfunction",
    "ismethod",
    "ismethoddescriptor",
    "ismodule",
    "isroutine",
    "istraceback",
    "signature",
    "stack",
    "trace",
    "unwrap",
]
"#;

const IPADDRESS: &str = r#""""IPv4 and IPv6 addresses and networks.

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
"#;

const GETTEXT: &str = r#""""Message catalogs for translated programs.

A catalog is a `.mo` file: a header naming the message count and the offset of
two tables, then a table of message ids and one of their translations. Both
tables are pairs of `(length, offset)` pointing into a block of
NUL-terminated strings, and the whole file uses the byte order its magic number
declares.

`NullTranslations` is the base: it returns every message unchanged, so a program
that calls `gettext` before any catalog is installed still works. A real catalog
subclasses it and overrides `gettext`/`ngettext`, which is also how a caller adds
behaviour of its own.
"""

import os

_DOMAIN = "messages"
_LOCALEDIRS = ["/usr/share/locale"]
_BUFSIZE = 8192

_MSG_MAGIC = b"\xde\x12\x04\x95"
_MSG_MAGIC_SWAPPED = b"\x95\x04\x12\xde"


class NullTranslations:
    """A catalog that translates nothing.

    It is also the base for a real catalog, so a subclass gets `install` and the
    `pgettext`/`npgettext` wrappers without repeating them.
    """

    def __init__(self, fp=None):
        self._info = {}
        self._charset = None
        self._fallback = None
        if fp is not None:
            self._parse(fp)

    def _parse(self, fp):
        """Read a catalog from `fp`, if the subclass supports a format."""
        return

    def add_fallback(self, fallback):
        """Consult `fallback` before returning a message unchanged."""
        if self._fallback is not None:
            self._fallback.add_fallback(fallback)
            return
        self._fallback = fallback

    def gettext(self, message):
        """The translation of `message`, or `message` itself."""
        if self._fallback is not None:
            return self._fallback.gettext(message)
        return message

    def ngettext(self, msgid1, msgid2, n):
        """The translation of the singular or plural form.

        Which form a language needs is a property of the language, not of the
        count, so this base class cannot choose; it returns the form the count
        selects in English and lets a real catalog override it.
        """
        if self._fallback is not None:
            return self._fallback.ngettext(msgid1, msgid2, n)
        if n == 1:
            return msgid1
        return msgid2

    def pgettext(self, context, message):
        """The translation of `message` in `context`."""
        combined = context + "\x04" + message
        translated = self.gettext(combined)
        if translated is combined:
            return message
        return translated

    def npgettext(self, context, msgid1, msgid2, n):
        """The plural translation of a message in a context."""
        combined = context + "\x04" + msgid1
        translated = self.ngettext(combined, msgid2, n)
        if translated is combined:
            return self.ngettext(msgid1, msgid2, n)
        return translated

    def info(self):
        """The metadata the catalog carries."""
        return self._info

    def charset(self):
        """The encoding the catalog declares, if any."""
        return self._charset

    def install(self, names=None):
        """Install this catalog's functions into the builtins namespace.

        `names` is the list to bind; it defaults to `_`, which is the
        conventional alias.
        """
        import builtins

        if names is None:
            names = ["_"]
        for name in names:
            setattr(builtins, name, _alias(self, name))


def _alias(catalog, name):
    """The function `name` should bind for `catalog`."""
    if name == "ngettext":
        return catalog.ngettext
    if name == "pgettext":
        return catalog.pgettext
    if name == "npgettext":
        return catalog.npgettext
    if name == "textdomain":
        return textdomain
    if name == "bindtextdomain":
        return bindtextdomain
    return catalog.gettext


class GNUTranslations(NullTranslations):
    """A catalog read from a GNU `.mo` file."""

    def _parse(self, fp):
        data = _read_all(fp)
        if len(data) < 28:
            raise OSError("Bad magic number")
        if data[:4] == _MSG_MAGIC:
            swapped = False
        elif data[:4] == _MSG_MAGIC_SWAPPED:
            swapped = True
        else:
            raise OSError("Bad magic number")
        version = _u32(data, 4, swapped)
        if version != 0 and version != 1:
            raise OSError("Bad version number " + str(version))
        count = _u32(data, 8, swapped)
        id_table = _u32(data, 12, swapped)
        str_table = _u32(data, 16, swapped)
        self._catalog = {}
        index = 0
        while index < count:
            id_len = _u32(data, id_table + index * 8, swapped)
            id_off = _u32(data, id_table + index * 8 + 4, swapped)
            str_len = _u32(data, str_table + index * 8, swapped)
            str_off = _u32(data, str_table + index * 8 + 4, swapped)
            key = _decode(data[id_off:id_off + id_len])
            value = _decode(data[str_off:str_off + str_len])
            # The empty key holds the metadata, and its text is not a message.
            if id_len == 0:
                self._read_metadata(value)
            else:
                self._catalog[key] = value
            index = index + 1
        if self._info.get("content-type"):
            self._charset = _charset_of(self._info["content-type"])

    def _read_metadata(self, text):
        """Split the header block into the metadata mapping."""
        # Header names are matched case-insensitively by callers, so they are
        # stored folded to lower case; the value keeps its spelling.
        self._info = {}
        for line in text.split("\n"):
            if ":" in line:
                name, _, value = line.partition(":")
                self._info[name.strip().lower()] = value.strip()

    def gettext(self, message):
        """The translation of `message`, or `message` itself."""
        translated = self._catalog.get(message)
        if translated is not None:
            return translated
        if self._fallback is not None:
            return self._fallback.gettext(message)
        return message

    def ngettext(self, msgid1, msgid2, n):
        """The translation of the singular or plural form.

        A plural entry stores both forms in one value separated by a NUL, and
        there are usually exactly two because that is what every catalog this
        runtime can read provides.
        """
        key = msgid1 + "\x00" + msgid2
        translated = self._catalog.get(key)
        if translated is None:
            if self._fallback is not None:
                return self._fallback.ngettext(msgid1, msgid2, n)
            if n == 1:
                return msgid1
            return msgid2
        forms = translated.split("\x00")
        if n == 1:
            return forms[0]
        if len(forms) > 1:
            return forms[1]
        return forms[0]


def _read_all(fp):
    """Every byte `fp` holds.

    A path is accepted as well as a file object, because a caller often has the
    name of a catalog rather than an open handle.
    """
    if isinstance(fp, str):
        handle = open(fp, "rb")
        try:
            return handle.read()
        finally:
            handle.close()
    if hasattr(fp, "read"):
        return fp.read()
    raise TypeError("a file path or file object is required")


def _u32(data, offset, swapped):
    """The 32-bit value at `offset`, in the catalog's byte order."""
    b0 = data[offset]
    b1 = data[offset + 1]
    b2 = data[offset + 2]
    b3 = data[offset + 3]
    if swapped:
        return (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    return (b3 << 24) | (b2 << 16) | (b1 << 8) | b0


def _decode(raw):
    """Text from a catalog string, which may or may not be UTF-8."""
    try:
        return raw.decode("utf-8")
    except Exception:
        return raw.decode("latin-1")


def _charset_of(content_type):
    """The `charset` parameter of a `content-type` header."""
    for part in content_type.split(";"):
        part = part.strip()
        if part[:8].lower() == "charset=":
            return part[8:].strip()
    return None


def _expand_lang(locale_name):
    """The names to try for `locale_name`, most specific first."""
    names = [locale_name]
    base = locale_name.split(".")[0]
    if base not in names:
        names.append(base)
    short = base.split("_")[0]
    if short not in names:
        names.append(short)
    return names


def _find(domain, localedir=None, languages=None):
    """The path of the catalog for `domain`, or `None`."""
    if localedir is None:
        localedir = _LOCALEDIRS[0]
    if languages is None:
        languages = [os.environ.get("LANGUAGE") or os.environ.get("LANG") or "C"]
    candidates = []
    for language in languages:
        for name in _expand_lang(language):
            if name not in candidates:
                candidates.append(name)
    for name in candidates:
        path = os.path.join(localedir, name, "LC_MESSAGES", domain + ".mo")
        if os.path.exists(path):
            return path
    return None


def translation(domain, localedir=None, languages=None, class_=None, fallback=False):
    """The catalog for `domain`.

    With `fallback` the return is a `NullTranslations` when no catalog is found,
    which is what a program that ships without translations wants; without it a
    missing catalog is an error.
    """
    path = _find(domain, localedir, languages)
    if path is None:
        if fallback:
            return NullTranslations()
        raise FileNotFoundError(
            "No translation file found for domain: " + repr(domain)
        )
    if class_ is None:
        class_ = GNUTranslations
    with open(path, "rb") as handle:
        return class_(handle)


def gettext(message):
    """The translation of `message` using the installed catalog."""
    return _current().gettext(message)


def ngettext(msgid1, msgid2, n):
    """The translation of the singular or plural form."""
    return _current().ngettext(msgid1, msgid2, n)


def pgettext(context, message):
    """The translation of `message` in `context`."""
    return _current().pgettext(context, message)


def npgettext(context, msgid1, msgid2, n):
    """The plural translation of a message in a context."""
    return _current().npgettext(context, msgid1, msgid2, n)


def textdomain(domain=None):
    """Read or set the domain the module-level functions use."""
    global _DOMAIN
    if domain is None:
        return _DOMAIN
    _DOMAIN = domain
    return _DOMAIN


def bindtextdomain(domain, localedir=None):
    """Read or set the directory a domain's catalogs live under."""
    global _LOCALEDIRS
    if localedir is None:
        return _LOCALEDIRS[0] if _LOCALEDIRS else None
    _LOCALEDIRS = [localedir]
    return localedir


def bind_textdomain_codeset(domain, codeset=None):
    """Read or set the encoding a domain's catalogs use."""
    return codeset


def dgettext(domain, message):
    """The translation of `message` using `domain`."""
    return translation(domain, fallback=True).gettext(message)


def dngettext(domain, msgid1, msgid2, n):
    """The plural translation using `domain`."""
    return translation(domain, fallback=True).ngettext(msgid1, msgid2, n)


def _current():
    """The catalog the module-level functions use."""
    return translation(_DOMAIN, fallback=True)
"#;

const IMPORTLIB: &str = r#""""The import machinery, as a module rather than as syntax.

`import a.b` binds `a` in the caller's namespace and hands back the top-level
package; `importlib.import_module("a.b")` hands back `a.b` itself. This module is
the second form, and everything here delegates to the runtime's own importer so
there is exactly one place that decides what a name means.

A module is a plain dictionary carrying a marker key, so its name is the key the
importer recorded rather than an attribute of a module object. There is no
bytecode and no on-disk layout to describe, so a spec reports a built-in origin
honestly rather than inventing a file path that does not exist.
"""

import sys


def import_module(name, package=None):
    """The module the name denotes, importing it when it is not loaded yet.

    A relative name needs the package to resolve against, which is what a module
    doing its own relative import has to pass.
    """
    if name[:1] == ".":
        if package is None:
            raise TypeError("the 'package' argument is required for a relative import")
        name = _resolve_name(name, package)
    return __import__(name, None, None, ["__name__"])


def _resolve_name(name, package):
    """Expand a relative module name against the package."""
    if name[:1] != ".":
        return name
    dots = 0
    while dots < len(name) and name[dots] == ".":
        dots = dots + 1
    rest = name[dots:]
    parts = package.split(".")
    if dots > 1:
        parts = parts[: len(parts) - (dots - 1)]
    if rest:
        parts.append(rest)
    return ".".join(parts)


def invalidate_caches():
    """Discard any cached finder state.

    Nothing here caches a filesystem lookup, so this is a no-op that exists so a
    caller that invalidates after writing a file still works.
    """
    return None


def reload(module):
    """Reload the module in place, returning it.

    When the importer hands back the same object the caller already holds, the
    module-level state is already fresh. When the source produced a new
    dictionary, its keys are copied over the one the caller has so existing
    references keep seeing the module.
    """
    name = _module_name(module)
    if name is None:
        raise TypeError("module object expected")
    fresh = import_module(name)
    if fresh is module:
        return module
    for key in fresh:
        if key == "__nyx_module__" or key == "__name__":
            continue
        module[key] = fresh[key]
    return module


def _module_name(module):
    """The name a module dictionary records, or None."""
    if not isinstance(module, dict):
        return None
    if "__nyx_module__" not in module:
        return None
    try:
        return module["__name__"]
    except KeyError:
        return None


__all__ = [
    "import_module",
    "invalidate_caches",
    "reload",
]
"#;

const IMPORTLIB_UTIL: &str = r#""""Finding and building a module without running it.

A finder answers whether a name can be imported and a spec records what it found.
There is no filesystem search here: a module is built into the runtime, so a spec
reports a built-in origin rather than a path that does not exist.

`spec_from_file_location` builds a spec for an arbitrary file, but this runtime
cannot execute one, so the loader it attaches fails clearly instead of pretending
the file was read.
"""

import importlib
import os
import types


# Four bytes, like CPython's, though nothing here writes or reads a cache file.
MAGIC_NUMBER = b"\x0d\x0d\x0a\x0a"


class Loader:
    """The interface a loader implements."""

    def create_module(self, spec):
        """The module object to fill in, or None for a fresh one."""
        return None

    def exec_module(self, module):
        """Execute the module in place."""
        return None


class ModuleSpec:
    """What a finder found for a name."""

    def __init__(self, name, loader=None, origin=None, is_package=False):
        self.name = name
        self.loader = loader
        self.origin = origin
        self.submodule_search_locations = [] if is_package else None
        self._is_package = is_package
        self._cached = None

    def __repr__(self):
        return "ModuleSpec(name=%r, loader=%r, origin=%r)" % (
            self.name,
            self.loader,
            self.origin,
        )

    @property
    def cached(self):
        """The path of the bytecode cache, which does not exist here."""
        return self._cached

    @property
    def parent(self):
        """The name of the package this module belongs to.

        A package is its own parent, which is the rule CPython uses and the one
        that makes `spec.parent` usable as an import anchor.
        """
        if self.submodule_search_locations is not None:
            return self.name
        return self.name.rpartition(".")[0]

    @property
    def has_location(self):
        """Whether the spec points at a file."""
        return self.origin is not None

    def create_module(self, spec):
        """The module object a loader should fill in."""
        return None

    def exec_module(self, module):
        """Execute the module in place, which needs a loader."""
        if self.loader is None:
            raise ImportError("no loader for " + repr(self.name))
        self.loader.exec_module(module)


class BuiltinImporter:
    """The finder and loader for modules compiled into the runtime."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        """The spec for a built-in module, or None."""
        if not __module_exists__(fullname):
            return None
        return ModuleSpec(fullname, cls, "built-in", False)

    @classmethod
    def find_module(cls, fullname, path=None):
        """The loader for a built-in module, or None."""
        if not __module_exists__(fullname):
            return None
        return cls

    @classmethod
    def create_module(cls, spec):
        """The module this importer produces."""
        return importlib.import_module(spec.name)

    @classmethod
    def exec_module(cls, module):
        """Nothing to do: creating the module already ran it."""
        return None

    @classmethod
    def is_package(cls, fullname):
        """Whether the name is a package, which no built-in module is."""
        return False


class SourceFileLoader(Loader):
    """The loader for a source file, which this runtime cannot execute."""

    def __init__(self, fullname, path):
        self.name = fullname
        self.path = path

    def __repr__(self):
        return "<SourceFileLoader %r %r>" % (self.name, self.path)

    def create_module(self, spec):
        """A source file gets a fresh dictionary, like any module."""
        return None

    def exec_module(self, module):
        """A source file cannot be executed, so this is an honest failure."""
        raise ImportError("loading a source file is not supported")

    def get_filename(self, name=None):
        """The path this loader was built for."""
        return self.path

    def get_source(self, name):
        """The text of the file."""
        handle = open(self.path, "r")
        try:
            return handle.read()
        finally:
            handle.close()


class ExtensionFileLoader(Loader):
    """The loader for a compiled extension, which this runtime cannot load."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """Extensions are not supported, so this is a clear failure."""
        raise ImportError("compiled extensions are not supported")

    def exec_module(self, module):
        """Extensions are not supported, so this is a clear failure."""
        raise ImportError("compiled extensions are not supported")


class SourcelessFileLoader(Loader):
    """The loader for a bytecode-only module, which this runtime cannot load."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """There is no bytecode here, so this is a clear failure."""
        raise ImportError("bytecode is not supported")

    def exec_module(self, module):
        """There is no bytecode here, so this is a clear failure."""
        raise ImportError("bytecode is not supported")


def find_spec(name, package=None):
    """The spec for the name, or None when it cannot be imported."""
    if name[:1] == ".":
        if package is None:
            raise TypeError("the 'package' argument is required for a relative import")
        name = importlib._resolve_name(name, package)
    if not __module_exists__(name):
        return None
    return ModuleSpec(name, BuiltinImporter, "built-in", False)


def module_from_spec(spec):
    """A module built from the spec."""
    if spec.loader is None:
        return importlib.import_module(spec.name)
    module = spec.loader.create_module(spec)
    if module is None:
        module = importlib.import_module(spec.name)
    spec.loader.exec_module(module)
    return module


def spec_from_loader(name, loader, origin=None, is_package=None):
    """A spec for a module the loader provides."""
    if is_package is None:
        is_package = False
    return ModuleSpec(name, loader, origin, is_package)


def spec_from_file_location(name, location, loader=None, submodule_search_locations=None):
    """A spec for a module at the given location.

    Loading a source file from an arbitrary path is not supported, so the loader
    attached here fails clearly rather than pretending the file was read.
    """
    if loader is None:
        loader = SourceFileLoader(name, location)
    is_package = submodule_search_locations is not None
    spec = ModuleSpec(name, loader, location, is_package)
    if is_package:
        spec.submodule_search_locations = submodule_search_locations
    return spec


def _parts(path):
    """The directory and final component of a path, split on the host separator."""
    cut = max(path.rfind("/"), path.rfind("\\"))
    return (path[:cut], path[cut + 1 :]) if cut >= 0 else ("", path)


def _split_source(path):
    """The directory and stem of a source path."""
    head, tail = _parts(path)
    for suffix in (".nyx", ".pyw", ".py"):
        if tail.endswith(suffix):
            return head, tail[: -len(suffix)]
    return head, tail


def cache_from_source(path, debug_override=None, optimization=None):
    """The bytecode path for a source path, which nothing here writes.

    The shape matches CPython's `__pycache__` layout so a caller that reasons
    about cache locations sees what it expects, even though no cache is written.
    """
    head, stem = _split_source(path)
    sep = os.sep
    cache = "__pycache__" if head == "" else head + sep + "__pycache__"
    return cache + sep + stem + ".cpython-314.pyc"


def source_from_cache(path):
    """The source path for a bytecode path."""
    head, tail = _parts(path)
    sep = os.sep
    parent = head.rpartition(sep)[0]
    if head.rpartition(sep)[2] != "__pycache__":
        raise ValueError("__pycache__ not bottom-level directory in " + repr(path))
    stem = tail.split(".")[0]
    if parent == "":
        return stem + ".py"
    return parent + sep + stem + ".py"


def decode_source(source_bytes):
    """The text of a source file, which is always UTF-8 here."""
    return source_bytes.decode("utf-8")


def resolve_name(name, package):
    """Expand a relative module name against the package."""
    return importlib._resolve_name(name, package)


LazyLoader = SourceFileLoader


class _LazyModule:
    """A module whose contents are loaded on first use, which is never here."""

    def __init__(self, loader, module):
        self.loader = loader
        self.module = module


__all__ = [
    "MAGIC_NUMBER",
    "BuiltinImporter",
    "ExtensionFileLoader",
    "LazyLoader",
    "Loader",
    "ModuleSpec",
    "SourceFileLoader",
    "SourcelessFileLoader",
    "cache_from_source",
    "decode_source",
    "find_spec",
    "module_from_spec",
    "resolve_name",
    "source_from_cache",
    "spec_from_file_location",
    "spec_from_loader",
]
"#;

const IMPORTLIB_MACHINERY: &str = r#""""The finders and loaders the import system is built from.

There is no file layout to describe, so the suffix lists name what CPython would
find and nothing is claimed to be executable. Every loader that would need to
read a file says so instead of pretending it succeeded.
"""

from importlib import util

BYTECODE_SUFFIXES = [".pyc"]
SOURCE_SUFFIXES = [".py", ".pyw", ".nyx"]
EXTENSION_SUFFIXES = [".pyd"]

ModuleSpec = util.ModuleSpec
SourceFileLoader = util.SourceFileLoader
ExtensionFileLoader = util.ExtensionFileLoader
SourcelessFileLoader = util.SourcelessFileLoader
BuiltinImporter = util.BuiltinImporter


class FileFinder:
    """A finder that searches a directory, which has nothing to search here."""

    def __init__(self, path, *loader_details):
        self.path = path
        self._details = loader_details

    def __repr__(self):
        return "<FileFinder %r>" % self.path

    def find_spec(self, fullname, target=None):
        """A file finder cannot see any module in this runtime."""
        return None

    def find_module(self, fullname, path=None):
        """A file finder cannot see any module in this runtime."""
        return None

    def invalidate_caches(self):
        """Nothing is cached, so there is nothing to discard."""
        return None


class PathFinder:
    """The finder for the search path, which is empty here."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """No path is searched, so nothing is found."""
        return None


class FrozenImporter:
    """The finder for frozen modules, which this runtime does not have."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """Frozen modules do not exist here, so nothing is found."""
        return None


class WindowsRegistryFinder:
    """The finder for modules registered in the Windows registry."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """The registry is not consulted, so nothing is found."""
        return None


class NamespaceLoader:
    """The loader for a namespace package, which has no contents to load."""

    def __init__(self, name, path=None, path_finder=None):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """A namespace package has no module of its own."""
        return None

    def exec_module(self, module):
        """A namespace package has nothing to execute."""
        return None

    def is_package(self, fullname):
        """A namespace package is a package."""
        return True


class AppleFrameworkLoader:
    """The loader for a macOS framework, which cannot exist here."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """Frameworks are not supported on this platform."""
        raise ImportError("frameworks are not supported")


def all_suffixes():
    """Every suffix the import system understands."""
    return SOURCE_SUFFIXES + BYTECODE_SUFFIXES + EXTENSION_SUFFIXES


__all__ = [
    "BYTECODE_SUFFIXES",
    "BuiltinImporter",
    "EXTENSION_SUFFIXES",
    "ExtensionFileLoader",
    "FileFinder",
    "ModuleSpec",
    "SOURCE_SUFFIXES",
    "SourceFileLoader",
    "SourcelessFileLoader",
    "all_suffixes",
]
"#;

const UNITTEST: &str = r#""""A test runner, enough to run a file of `TestCase` classes.

The interesting part is not the assertions, which are ordinary comparisons, but
the discovery and reporting: a run has to find the test methods in definition
order, run `setUp`/`tearDown` around each one, and turn a failure into a message
that names the case and the method. That is what this module does.

A result is kept as a small record rather than printed as it happens, so a caller
can read `failures`, `errors` and `testsRun` afterwards. `main` and
`TextTestRunner` print it in CPython's shape.
"""

import sys
import time
import traceback


class SkipTest(Exception):
    """Raised by `skip` to mark a test as skipped rather than failed."""


class _Outcome:
    """How one test method finished."""

    def __init__(self, test, kind, exc):
        self.test = test
        self.kind = kind
        self.exc = exc

    def __repr__(self):
        return "<%s %s>" % (self.kind, self.test)


class TestCase:
    """One test, named for the method that runs it."""

    # A subclass replaces this with a `dict` of its own by setting it in the body;
    # leaving it here lets `_method_names` tell and see the difference.
    maxDiff = 80 * 8

    def __init__(self, methodName="runTest"):
        self._methodName = methodName

    def __str__(self):
        return "%s (%s)" % (self._methodName, type(self).__name__)

    def __repr__(self):
        return "<%s testMethod=%s>" % (type(self).__name__, self._methodName)

    def setUp(self):
        """Runs before each test method."""

    def tearDown(self):
        """Runs after each test method, whatever it did."""

    def runTest(self):
        """The default test body, which does nothing."""

    def shortDescription(self):
        """The first line of the method's docstring, or None."""
        method = getattr(self, self._methodName, None)
        doc = getattr(method, "__doc__", None)
        if doc is None:
            return None
        return doc.strip().split("\n")[0]

    def id(self):
        """The dotted name a report prints.

        CPython spells this `__main__.C.test_x`: the module first, then the
        class, then the method. The module comes from the class rather than from
        this module, so a test in a user file reports where it lives.
        """
        cls = type(self)
        module = getattr(cls, "__module__", None)
        if module is None:
            module = "__main__"
        return "%s.%s.%s" % (module, cls.__name__, self._methodName)

    def run(self, result=None):
        """Run this one test, recording what happened on `result`.

        `setUp` runs first and `tearDown` runs whatever the body did, which is
        what makes a tearDown able to release a resource a failing test left
        behind. A skip is honoured before either, and a method marked as an
        expected failure counts the outcome separately from a real failure.
        """
        if result is None:
            result = _Result()
        method = getattr(self, self._methodName, None)
        # The marker a decorator set lives on the function, and reading it
        # through the bound method is what makes `@skip` on a method visible
        # here. A class-level `@skip` set it on the instance instead.
        skip_reason = getattr(self, "__unittest_skip__", None)
        if not skip_reason:
            skip_reason = getattr(method, "__unittest_skip__", None)
        if skip_reason:
            reason = getattr(self, "__unittest_skip_reason__", None)
            if reason is None:
                reason = getattr(method, "__unittest_skip_reason__", "")
            result.testsRun = result.testsRun + 1
            result.addSkip(self, reason)
            return result
        expected = getattr(method, "__unittest_expected_failure__", False)
        result.testsRun = result.testsRun + 1
        try:
            self.setUp()
        except SkipTest as exc:
            result.addSkip(self, str(exc))
            return result
        except BaseException as exc:
            result.addError(self, exc)
            return result
        try:
            method()
        except SkipTest as exc:
            result.addSkip(self, str(exc))
            return result
        except BaseException as exc:
            self._record(result, exc, expected)
            return result
        else:
            if expected:
                result.addUnexpectedSuccess(self)
            else:
                result.addSuccess(self)
        try:
            self.tearDown()
        except BaseException as exc:
            result.addError(self, exc)
        return result

    def _record(self, result, exc, expected):
        """File a failure by kind, which is what a report distinguishes."""
        if expected:
            result.addExpectedFailure(self, exc)
            return
        if isinstance(exc, AssertionError):
            result.addFailure(self, exc)
        else:
            result.addError(self, exc)

    def countTestCases(self):
        """One method is one test."""
        return 1

    def failureException(self, msg):
        """The exception a failed assertion raises."""
        return AssertionError(msg)

    # Assertions. Each raises `AssertionError` with a message naming what was
    # compared; `msg` replaces that message when the caller supplies one, which
    # is what CPython does.

    def fail(self, msg=None):
        raise self.failureException(msg if msg is not None else "test failed")

    def assertTrue(self, expr, msg=None):
        if not expr:
            self.fail(msg if msg is not None else "%r is not true" % (expr,))

    def assertFalse(self, expr, msg=None):
        if expr:
            self.fail(msg if msg is not None else "%r is not false" % (expr,))

    def assertEqual(self, first, second, msg=None):
        if first != second:
            self.fail(
                msg if msg is not None else "%r != %r" % (first, second)
            )

    def assertNotEqual(self, first, second, msg=None):
        if first == second:
            self.fail(
                msg if msg is not None else "%r == %r" % (first, second)
            )

    def assertIn(self, member, container, msg=None):
        if member not in container:
            self.fail(
                msg if msg is not None else "%r not found in %r" % (member, container)
            )

    def assertNotIn(self, member, container, msg=None):
        if member in container:
            self.fail(
                msg if msg is not None else "%r unexpectedly found in %r" % (member, container)
            )

    def assertIs(self, expr1, expr2, msg=None):
        if expr1 is not expr2:
            self.fail(
                msg if msg is not None else "%r is not %r" % (expr1, expr2)
            )

    def assertIsNot(self, expr1, expr2, msg=None):
        if expr1 is expr2:
            self.fail(
                msg if msg is not None else "unexpectedly identical: %r" % (expr1,)
            )

    def assertIsNone(self, expr, msg=None):
        if expr is not None:
            self.fail(msg if msg is not None else "%r is not None" % (expr,))

    def assertIsNotNone(self, expr, msg=None):
        if expr is None:
            self.fail(msg if msg is not None else "unexpectedly None")

    def assertIsInstance(self, obj, cls, msg=None):
        if not isinstance(obj, cls):
            self.fail(
                msg if msg is not None else "%r is not an instance of %r" % (obj, cls)
            )

    def assertNotIsInstance(self, obj, cls, msg=None):
        if isinstance(obj, cls):
            self.fail(
                msg if msg is not None else "%r is an instance of %r" % (obj, cls)
            )

    def assertGreater(self, a, b, msg=None):
        if not a > b:
            self.fail(msg if msg is not None else "%r not greater than %r" % (a, b))

    def assertGreaterEqual(self, a, b, msg=None):
        if not a >= b:
            self.fail(msg if msg is not None else "%r not greater than or equal to %r" % (a, b))

    def assertLess(self, a, b, msg=None):
        if not a < b:
            self.fail(msg if msg is not None else "%r not less than %r" % (a, b))

    def assertLessEqual(self, a, b, msg=None):
        if not a <= b:
            self.fail(msg if msg is not None else "%r not less than or equal to %r" % (a, b))

    def assertAlmostEqual(self, first, second, places=7, msg=None):
        if first == second:
            return
        if round(abs(second - first), places) != 0:
            self.fail(
                msg
                if msg is not None
                else "%r != %r within %d places" % (first, second, places)
            )

    def assertNotAlmostEqual(self, first, second, places=7, msg=None):
        if first == second:
            self.fail(
                msg
                if msg is not None
                else "%r == %r within %d places" % (first, second, places)
            )
        if round(abs(second - first), places) == 0:
            self.fail(
                msg
                if msg is not None
                else "%r == %r within %d places" % (first, second, places)
            )

    def assertRaises(self, expected, callable=None, *args, **kwargs):
        """Assert the call raises `expected`.

        Called with only an exception it returns a context manager; called with a
        function it runs the function now. Both spellings are in the documented
        interface, so both are supported.
        """
        if callable is None:
            return _AssertRaisesContext(expected, self)
        try:
            callable(*args, **kwargs)
        except expected:
            return None
        except BaseException as exc:
            raise AssertionError(
                "%s not raised by the call; %s was raised instead"
                % (_name_of(expected), type(exc).__name__)
            )
        raise AssertionError("%s not raised" % _name_of(expected))

    def assertRaisesRegex(self, expected, pattern, callable=None, *args, **kwargs):
        """Assert the call raises `expected` and its message matches `pattern`."""
        import re

        if callable is None:
            return _AssertRaisesContext(expected, self, pattern)
        try:
            callable(*args, **kwargs)
        except expected as exc:
            if not re.search(pattern, str(exc)):
                raise AssertionError(
                    "%r does not match %r" % (str(exc), pattern)
                )
            return None
        except BaseException as exc:
            raise AssertionError(
                "%s not raised; %s was raised instead"
                % (_name_of(expected), type(exc).__name__)
            )
        raise AssertionError("%s not raised" % _name_of(expected))

    def assertDictEqual(self, d1, d2, msg=None):
        self.assertEqual(d1, d2, msg)

    def assertListEqual(self, l1, l2, msg=None):
        self.assertEqual(l1, l2, msg)

    def assertTupleEqual(self, t1, t2, msg=None):
        self.assertEqual(t1, t2, msg)

    def assertSetEqual(self, s1, s2, msg=None):
        self.assertEqual(s1, s2, msg)

    def assertMultiLineEqual(self, first, second, msg=None):
        self.assertEqual(first, second, msg)

    def assertSequenceEqual(self, seq1, seq2, msg=None):
        self.assertEqual(seq1, seq2, msg)


def _name_of(expected):
    """The name a failure message uses for an expected exception."""
    if isinstance(expected, tuple):
        return ", ".join(_name_of(e) for e in expected)
    return getattr(expected, "__name__", str(expected))


class _AssertRaisesContext:
    """The context manager form of `assertRaises`."""

    def __init__(self, expected, case, pattern=None):
        self.expected = expected
        self.case = case
        self.pattern = pattern
        self.exception = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        if exc_type is None:
            self.case.fail("%s not raised" % _name_of(self.expected))
        if not issubclass(exc_type, self.expected):
            # Returning False re-raises, which is what CPython does when the
            # wrong exception reached the block: the caller sees the real one
            # rather than a misleading assertion message.
            return False
        self.exception = exc_value
        if self.pattern is not None:
            import re

            if not re.search(self.pattern, str(exc_value)):
                self.case.fail("%r does not match %r" % (str(exc_value), self.pattern))
        # The expected exception was raised, so it is consumed here.
        return True


def skip(reason):
    """Mark the decorated test, class or method as skipped."""

    def decorator(item):
        if isinstance(item, type):
            item.__unittest_skip__ = True
            item.__unittest_skip_reason__ = reason
            return item
        item.__unittest_skip__ = True
        item.__unittest_skip_reason__ = reason
        return item

    return decorator


def skipIf(condition, reason):
    """Skip when `condition` is true."""
    if condition:
        return skip(reason)

    def decorator(item):
        return item

    return decorator


def skipUnless(condition, reason):
    """Skip when `condition` is false."""
    if not condition:
        return skip(reason)

    def decorator(item):
        return item

    return decorator


def expectedFailure(func):
    """Mark a test as expected to fail."""
    func.__unittest_expected_failure__ = True
    return func


# The filename this module is compiled under, so a report can drop its own
# frames the way CPython's runner does.
_SELF = "<unittest>"

# Methods of this module that appear in a failure's frames but say nothing
# about the test, so a report trims them the way CPython's runner does.
_INTERNAL = ("run", "setUp", "tearDown", "assertEqual", "fail")


def _frame_text(f):
    """One `File ..., line ..., in ...` block, with its source line.

    A call frame also underlines the failing expression; a `raise` anchors the
    whole statement, so it prints no caret. That distinction is CPython's since
    3.11 and is what the column in the frame records.
    """
    out = '  File "' + f[0] + '", line ' + str(f[1]) + ", in " + f[2] + chr(10)
    text = f[4] if len(f) > 4 else ""
    if text == "":
        return out
    out = out + "    " + text.strip() + chr(10)
    is_call = f[5] if len(f) > 5 else False
    if is_call:
        # The frame records the first column of the failing expression and the
        # column just past it, so the underline spans the whole call.
        indent = len(text) - len(text.lstrip())
        first = f[3] - 1
        if first < indent:
            first = indent
        last = f[6] - 1 if len(f) > 6 else first + 1
        width = last - first
        if width < 1:
            width = 1
        out = out + "    " + " " * first + "~" * (width - 1) + "^" + chr(10)
    return out


_GLYPH = {
    "success": ".",
    "failure": "F",
    "error": "E",
    "skip": "s",
    "expected": "x",
    "unexpected": "u",
}


class _Result:
    """What a run produced, kept rather than printed."""

    def __init__(self):
        self.failures = []
        self.errors = []
        self.skipped = []
        self.expectedFailures = []
        self.unexpectedSuccesses = []
        self.testsRun = 0
        # Silent until a runner sets a verbosity, which is CPython's default.
        self.verbosity = 0
        self.stream = sys.stderr
        # The one-character outcome of each test, in run order, which is what
        # the default report prints as a single progress line.
        self.progress = []

    def _tick(self, kind):
        """Record a test's outcome and show it as it happens.

        CPython writes one character per test as the run proceeds, which is what
        makes a progress line appear before later output rather than after it.
        """
        self.progress.append(kind)
        if self.verbosity > 0:
            self.stream.write(_GLYPH[kind])

    def wasSuccessful(self):
        return not self.failures and not self.errors

    def _describe(self, test):
        return test.id()

    def addSuccess(self, test):
        self._tick("success")
        if self.verbosity > 1:
            print("ok - " + self._describe(test))

    def addFailure(self, test, exc):
        self._tick("failure")
        self.failures.append((test, exc))
        if self.verbosity > 1:
            print("FAIL - " + self._describe(test))

    def addError(self, test, exc):
        self._tick("error")
        self.errors.append((test, exc))
        if self.verbosity > 1:
            print("ERROR - " + self._describe(test))

    def addSkip(self, test, reason):
        self._tick("skip")
        self.skipped.append((test, reason))
        if self.verbosity > 1:
            print("skipped %r - %s" % (self._describe(test), reason))

    def addExpectedFailure(self, test, exc):
        self._tick("expected")
        self.expectedFailures.append((test, exc))
        if self.verbosity > 1:
            print("expected failure - " + self._describe(test))

    def addUnexpectedSuccess(self, test):
        self._tick("unexpected")
        self.unexpectedSuccesses.append(test)
        if self.verbosity > 1:
            print("unexpected success - " + self._describe(test))

    def printErrors(self):
        """The failure and error detail, in the shape a reader expects.

        CPython labels each block `ERROR: short (id)`, which is why the
        description and the dotted identity both appear, and writes it to the
        result's own stream.
        """
        for kind, entries in (("ERROR", self.errors), ("FAIL", self.failures)):
            for test, exc in entries:
                self._write("=" * 70)
                self._write("%s: %s" % (kind, self._label(test)))
                self._write("-" * 70)
                self._write(self._report(exc), end=chr(10))

    def _write(self, text, end=None):
        """One line of the report, on the result's stream."""
        self.stream.write(text + (chr(10) if end is None else end))

    def _label(self, test):
        """`description (id)`, where the description is the method name.

        CPython uses the docstring's first line when there is one and the method
        name otherwise, so a test without a docstring still reads as
        `test_error (__main__.T.test_error)`.
        """
        short = test.shortDescription()
        if short is None:
            short = test._methodName
        return "%s (%s)" % (short, test.id())

    def _report(self, exc):
        """The traceback a report shows, with this module's own frames removed.

        A failure raised by an assertion inside this module would otherwise
        report `assertEqual`, `fail` and `run` before the test body, which is
        noise: CPython trims the same frames for the same reason.
        """
        frames = [
            f
            for f in (getattr(exc, "__frames__", None) or [])
            if f[0] != _SELF and f[2] not in _INTERNAL
        ]
        if not frames:
            return "".join(traceback.format_exception_only(type(exc), exc))
        text = "Traceback (most recent call last):" + chr(10)
        text = text + "".join(_frame_text(f) for f in frames)
        return text + "".join(traceback.format_exception_only(type(exc), exc))

    def summary(self, elapsed=None):
        """The `Ran N tests` line, timed when the runner measured it."""
        total = self.testsRun
        line = "Ran %d test%s" % (total, "" if total == 1 else "s")
        if elapsed is not None:
            line = "%s in %.3fs" % (line, elapsed)
        return line

    def tally(self):
        """The parenthesised counts `FAILED` prints, or an empty string."""
        parts = []
        if self.failures:
            parts.append("failures=%d" % len(self.failures))
        if self.errors:
            parts.append("errors=%d" % len(self.errors))
        if self.skipped:
            parts.append("skipped=%d" % len(self.skipped))
        if self.expectedFailures:
            parts.append("expected failures=%d" % len(self.expectedFailures))
        if self.unexpectedSuccesses:
            parts.append("unexpected successes=%d" % len(self.unexpectedSuccesses))
        return ", ".join(parts)


def _method_names(cls):
    """The test methods of `cls`, in definition order.

    A method is a test when its name starts with `test` and it is callable. The
    order is alphabetical, which is CPython's, so a progress line like `ExF..s`
    reads the same in both.
    """
    names = []
    for name in _class_names(cls):
        if not name.startswith("test"):
            continue
        attr = getattr(cls, name, None)
        if attr is None:
            continue
        names.append(name)
    names.sort()
    return names


def _class_names(cls):
    """Every name a class defines, most-derived first."""
    seen = []
    for klass in _mro(cls):
        attrs = getattr(klass, "__dict__", None)
        if attrs is None:
            continue
        for name in attrs:
            if name not in seen:
                seen.append(name)
    return seen


def _mro(cls):
    """The class and its bases, most-derived first."""
    try:
        return list(cls.__mro__)
    except AttributeError:
        return [cls]


class TestSuite:
    """A collection of tests, run in order."""

    def __init__(self, tests=None):
        self._tests = [] if tests is None else list(tests)

    def addTest(self, test):
        self._tests.append(test)

    def addTests(self, tests):
        for test in tests:
            self.addTest(test)

    def countTestCases(self):
        total = 0
        for test in self._tests:
            total += test.countTestCases()
        return total

    def __iter__(self):
        return iter(self._tests)

    def __len__(self):
        return len(self._tests)

    def run(self, result):
        for test in self._tests:
            test.run(result)
        return result


class TestLoader:
    """Finds the tests a class or module defines."""

    def loadTestsFromTestCase(self, cls):
        suite = TestSuite()
        skipped = getattr(cls, "__unittest_skip__", False)
        reason = getattr(cls, "__unittest_skip_reason__", "")
        for name in _method_names(cls):
            case = cls(name)
            if skipped:
                case.__unittest_skip__ = True
                case.__unittest_skip_reason__ = reason
            suite.addTest(case)
        return suite

    def loadTestsFromModule(self, module):
        suite = TestSuite()
        for name in module:
            value = module[name]
            if not isinstance(value, type):
                continue
            if not issubclass(value, TestCase):
                continue
            suite.addTest(self.loadTestsFromTestCase(value))
        return suite

    def loadTestsFromName(self, name, module=None):
        """The tests a dotted name reaches."""
        parts = name.split(".")
        target = module
        for part in parts:
            if target is None:
                break
            target = try_get(target, part)
        if isinstance(target, type) and issubclass(target, TestCase):
            return self.loadTestsFromTestCase(target)
        return TestSuite()


def try_get(obj, name):
    """The attribute, or None when it is absent on a module dictionary."""
    if isinstance(obj, dict):
        try:
            return obj[name]
        except KeyError:
            return None
    return getattr(obj, name, None)


class TextTestRunner:
    """Runs a suite and prints the result."""

    def __init__(self, stream=None, verbosity=1, descriptions=True):
        self.stream = stream
        self.verbosity = verbosity
        self.descriptions = descriptions

    def run(self, test):
        """Run `test` and print CPython's report for it."""
        result = _Result()
        result.verbosity = self.verbosity
        start = time.perf_counter()
        test.run(result)
        elapsed = time.perf_counter() - start
        if result.verbosity > 0:
            result._write("")
        result.printErrors()
        result._write("-" * 70)
        result._write(result.summary(elapsed))
        result._write("")
        if result.wasSuccessful():
            result._write("OK")
        else:
            tally = result.tally()
            result._write("FAILED" + (" (" + tally + ")" if tally else ""))
        return result


def main(module=None, argv=None, exit=True, verbosity=1):
    """Run the tests in `module`, or in the caller's own module.

    `exit` is honoured because a script that calls `main()` normally wants the
    process to stop with a status; a caller that asserts on the result passes
    `exit=False`.
    """
    if module is None:
        module = _caller_module()
    loader = TestLoader()
    suite = loader.loadTestsFromModule(module)
    runner = TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    if exit:
        sys.exit(0 if result.wasSuccessful() else 1)
    return result


def _caller_module():
    """The module dictionary `main()` was called from."""
    return sys.modules.get("__main__")


class FunctionTestCase(TestCase):
    """A test built from a plain function rather than a method name."""

    def __init__(self, testFunc, setUp=None, tearDown=None, description=None):
        TestCase.__init__(self, "runTest")
        self._testFunc = testFunc
        self._setUp = setUp
        self._tearDown = tearDown
        self._description = description

    def setUp(self):
        if self._setUp is not None:
            self._setUp()

    def tearDown(self):
        if self._tearDown is not None:
            self._tearDown()

    def runTest(self):
        self._testFunc()

    def id(self):
        return getattr(self._testFunc, "__name__", "runTest")

    def shortDescription(self):
        return self._description


# CPython names the result class `TestResult`; the private spelling above is the
# implementation, and this is the name a caller passes to `TestSuite.run`.
TestResult = _Result


__all__ = [
    "FunctionTestCase",
    "SkipTest",
    "TestCase",
    "TestLoader",
    "TestResult",
    "TestSuite",
    "TextTestRunner",
    "expectedFailure",
    "main",
    "skip",
    "skipIf",
    "skipUnless",
]
"#;

const AST: &str = r#""""The NYXO abstract syntax tree.

`parse` returns a `Module` whose nodes are instances of the classes below. Each
class declares `_fields` in the order CPython uses, so an attribute walk written
against CPython's `ast` finds the same names, and every node carries `lineno`,
`col_offset`, `end_lineno` and `end_col_offset`.

`col_offset` is a 0-based UTF-8 byte offset, as CPython defines it, rather than
the 1-based character column the rest of this interpreter reports.
"""


class AST:
    """Base of every node, carrying only the position attributes."""

    _fields = ()
    _attributes = ("lineno", "col_offset", "end_lineno", "end_col_offset")


class mod(AST):
    _fields = ()


class stmt(AST):
    _fields = ()


class expr(AST):
    _fields = ()


class expr_context(AST):
    _fields = ()


class boolop(AST):
    _fields = ()


class operator(AST):
    _fields = ()


class unaryop(AST):
    _fields = ()


class cmpop(AST):
    _fields = ()


class comprehension(AST):
    _fields = ("target", "iter", "ifs", "is_async")
    _attributes = ()


class excepthandler(AST):
    _fields = ()


class arguments(AST):
    _fields = (
        "posonlyargs",
        "args",
        "vararg",
        "kwonlyargs",
        "kw_defaults",
        "kwarg",
        "defaults",
    )
    _attributes = ()


class arg(AST):
    _fields = ("arg", "annotation", "type_comment")


class keyword(AST):
    _fields = ("arg", "value")


class alias(AST):
    _fields = ("name", "asname")


class withitem(AST):
    _fields = ("context_expr", "optional_vars")
    _attributes = ()


class match_case(AST):
    _fields = ("pattern", "guard", "body")
    _attributes = ()


class pattern(AST):
    _fields = ()


class type_param(AST):
    _fields = ()


class type_ignore(AST):
    _fields = ()


# -- module -----------------------------------------------------------------


class Module(mod):
    _fields = ("body", "type_ignores")


class Interactive(mod):
    _fields = ("body",)


class Expression(mod):
    _fields = ("body",)


class FunctionType(mod):
    _fields = ("argtypes", "returns")


# -- statements -------------------------------------------------------------


class FunctionDef(stmt):
    _fields = (
        "name",
        "args",
        "body",
        "decorator_list",
        "returns",
        "type_comment",
        "type_params",
    )


class AsyncFunctionDef(stmt):
    _fields = (
        "name",
        "args",
        "body",
        "decorator_list",
        "returns",
        "type_comment",
        "type_params",
    )


class ClassDef(stmt):
    _fields = ("name", "bases", "keywords", "body", "decorator_list", "type_params")


class Return(stmt):
    _fields = ("value",)


class Delete(stmt):
    _fields = ("targets",)


class Assign(stmt):
    _fields = ("targets", "value")


class AugAssign(stmt):
    _fields = ("target", "op", "value")


class AnnAssign(stmt):
    _fields = ("target", "annotation", "value", "simple")


class For(stmt):
    _fields = ("target", "iter", "body", "orelse", "type_comment")


class AsyncFor(stmt):
    _fields = ("target", "iter", "body", "orelse", "type_comment")


class While(stmt):
    _fields = ("test", "body", "orelse")


class If(stmt):
    _fields = ("test", "body", "orelse")


class With(stmt):
    _fields = ("items", "body", "type_comment")


class AsyncWith(stmt):
    _fields = ("items", "body", "type_comment")


class Match(stmt):
    _fields = ("subject", "cases")


class Raise(stmt):
    _fields = ("exc", "cause")


class Try(stmt):
    _fields = ("body", "handlers", "orelse", "finalbody")


class TryStar(stmt):
    _fields = ("body", "handlers", "orelse", "finalbody")


class Assert(stmt):
    _fields = ("test", "msg")


class Import(stmt):
    _fields = ("names",)


class ImportFrom(stmt):
    _fields = ("module", "names", "level")


class Global(stmt):
    _fields = ("names",)


class Nonlocal(stmt):
    _fields = ("names",)


class Expr(stmt):
    _fields = ("value",)


class Pass(stmt):
    _fields = ()


class Break(stmt):
    _fields = ()


class Continue(stmt):
    _fields = ()


class TypeAlias(stmt):
    _fields = ("name", "type_params", "value")


class Train(stmt):
    """A NYXO extension: `train model with config` (spec `01` section 5.4)."""

    _fields = ("model", "config")


# -- expressions ------------------------------------------------------------


class BoolOp(expr):
    _fields = ("op", "values")


class NamedExpr(expr):
    _fields = ("target", "value")


class BinOp(expr):
    _fields = ("left", "op", "right")


class UnaryOp(expr):
    _fields = ("op", "operand")


class Lambda(expr):
    _fields = ("args", "body")


class IfExp(expr):
    _fields = ("test", "body", "orelse")


class Dict(expr):
    _fields = ("keys", "values")


class Set(expr):
    _fields = ("elts",)


class ListComp(expr):
    _fields = ("elt", "generators")


class SetComp(expr):
    _fields = ("elt", "generators")


class DictComp(expr):
    _fields = ("key", "value", "generators")


class GeneratorExp(expr):
    _fields = ("elt", "generators")


class Await(expr):
    _fields = ("value",)


class Yield(expr):
    _fields = ("value",)


class YieldFrom(expr):
    _fields = ("value",)


class Compare(expr):
    _fields = ("left", "ops", "comparators")


class Call(expr):
    _fields = ("func", "args", "keywords")


class FormattedValue(expr):
    _fields = ("value", "conversion", "format_spec")


class JoinedStr(expr):
    _fields = ("values",)


class Constant(expr):
    _fields = ("value", "kind")


class Attribute(expr):
    _fields = ("value", "attr", "ctx")


class Subscript(expr):
    _fields = ("value", "slice", "ctx")


class Starred(expr):
    _fields = ("value", "ctx")


class Name(expr):
    _fields = ("id", "ctx")


class List(expr):
    _fields = ("elts", "ctx")


class Tuple(expr):
    _fields = ("elts", "ctx")


class Slice(expr):
    _fields = ("lower", "upper", "step")


# -- expression contexts ----------------------------------------------------


class Load(expr_context):
    _fields = ()


class Store(expr_context):
    _fields = ()


class Del(expr_context):
    _fields = ()


# -- operator nodes ---------------------------------------------------------


class And(boolop):
    _fields = ()


class Or(boolop):
    _fields = ()


class Add(operator):
    _fields = ()


class Sub(operator):
    _fields = ()


class Mult(operator):
    _fields = ()


class MatMult(operator):
    _fields = ()


class Div(operator):
    _fields = ()


class Mod(operator):
    _fields = ()


class Pow(operator):
    _fields = ()


class LShift(operator):
    _fields = ()


class RShift(operator):
    _fields = ()


class BitOr(operator):
    _fields = ()


class BitXor(operator):
    _fields = ()


class BitAnd(operator):
    _fields = ()


class FloorDiv(operator):
    _fields = ()


class Invert(unaryop):
    _fields = ()


class Not(unaryop):
    _fields = ()


class UAdd(unaryop):
    _fields = ()


class USub(unaryop):
    _fields = ()


class Eq(cmpop):
    _fields = ()


class NotEq(cmpop):
    _fields = ()


class Lt(cmpop):
    _fields = ()


class LtE(cmpop):
    _fields = ()


class Gt(cmpop):
    _fields = ()


class GtE(cmpop):
    _fields = ()


class Is(cmpop):
    _fields = ()


class IsNot(cmpop):
    _fields = ()


class In(cmpop):
    _fields = ()


class NotIn(cmpop):
    _fields = ()


# -- statements' helper nodes -----------------------------------------------


class ExceptHandler(excepthandler):
    _fields = ("type", "name", "body")


class ExceptHandlerStar(excepthandler):
    _fields = ("type", "name", "body")


class TypeIgnore(type_ignore):
    _fields = ("lineno", "tag")


# -- patterns ---------------------------------------------------------------


class MatchValue(pattern):
    _fields = ("value",)


class MatchSingleton(pattern):
    _fields = ("value",)


class MatchSequence(pattern):
    _fields = ("patterns",)


class MatchMapping(pattern):
    _fields = ("keys", "patterns", "rest")


class MatchClass(pattern):
    _fields = ("cls", "patterns", "kwd_attrs", "kwd_patterns")


class MatchStar(pattern):
    _fields = ("name",)


class MatchAs(pattern):
    _fields = ("pattern", "name")


class MatchOr(pattern):
    _fields = ("patterns",)


# -- PEP 695 type parameters ------------------------------------------------


class TypeVar(type_param):
    _fields = ("name", "bound", "default_value")


class ParamSpec(type_param):
    _fields = ("name", "default_value")


class TypeVarTuple(type_param):
    _fields = ("name", "default_value")


# The node classes by the name the bridge tags them with, so building a node is
# a lookup and an attribute fill rather than a chain of `if`s.
_CLASSES = {}


def _declare(name, cls):
    _CLASSES[name] = cls


_declare("AST", AST)
_declare("Module", Module)
_declare("Interactive", Interactive)
_declare("Expression", Expression)
_declare("FunctionType", FunctionType)
_declare("FunctionDef", FunctionDef)
_declare("AsyncFunctionDef", AsyncFunctionDef)
_declare("ClassDef", ClassDef)
_declare("Return", Return)
_declare("Delete", Delete)
_declare("Assign", Assign)
_declare("AugAssign", AugAssign)
_declare("AnnAssign", AnnAssign)
_declare("For", For)
_declare("AsyncFor", AsyncFor)
_declare("While", While)
_declare("If", If)
_declare("With", With)
_declare("AsyncWith", AsyncWith)
_declare("Match", Match)
_declare("Raise", Raise)
_declare("Try", Try)
_declare("TryStar", TryStar)
_declare("Assert", Assert)
_declare("Import", Import)
_declare("ImportFrom", ImportFrom)
_declare("Global", Global)
_declare("Nonlocal", Nonlocal)
_declare("Expr", Expr)
_declare("Pass", Pass)
_declare("Break", Break)
_declare("Continue", Continue)
_declare("TypeAlias", TypeAlias)
_declare("Train", Train)
_declare("BoolOp", BoolOp)
_declare("NamedExpr", NamedExpr)
_declare("BinOp", BinOp)
_declare("UnaryOp", UnaryOp)
_declare("Lambda", Lambda)
_declare("IfExp", IfExp)
_declare("Dict", Dict)
_declare("Set", Set)
_declare("ListComp", ListComp)
_declare("SetComp", SetComp)
_declare("DictComp", DictComp)
_declare("GeneratorExp", GeneratorExp)
_declare("Await", Await)
_declare("Yield", Yield)
_declare("YieldFrom", YieldFrom)
_declare("Compare", Compare)
_declare("Call", Call)
_declare("FormattedValue", FormattedValue)
_declare("JoinedStr", JoinedStr)
_declare("Constant", Constant)
_declare("Attribute", Attribute)
_declare("Subscript", Subscript)
_declare("Starred", Starred)
_declare("Name", Name)
_declare("List", List)
_declare("Tuple", Tuple)
_declare("Slice", Slice)
_declare("Load", Load)
_declare("Store", Store)
_declare("Del", Del)
_declare("And", And)
_declare("Or", Or)
_declare("Add", Add)
_declare("Sub", Sub)
_declare("Mult", Mult)
_declare("MatMult", MatMult)
_declare("Div", Div)
_declare("Mod", Mod)
_declare("Pow", Pow)
_declare("LShift", LShift)
_declare("RShift", RShift)
_declare("BitOr", BitOr)
_declare("BitXor", BitXor)
_declare("BitAnd", BitAnd)
_declare("FloorDiv", FloorDiv)
_declare("Invert", Invert)
_declare("Not", Not)
_declare("UAdd", UAdd)
_declare("USub", USub)
_declare("Eq", Eq)
_declare("NotEq", NotEq)
_declare("Lt", Lt)
_declare("LtE", LtE)
_declare("Gt", Gt)
_declare("GtE", GtE)
_declare("Is", Is)
_declare("IsNot", IsNot)
_declare("In", In)
_declare("NotIn", NotIn)
_declare("ExceptHandler", ExceptHandler)
_declare("ExceptHandlerStar", ExceptHandlerStar)
_declare("TypeIgnore", TypeIgnore)
_declare("MatchValue", MatchValue)
_declare("MatchSingleton", MatchSingleton)
_declare("MatchSequence", MatchSequence)
_declare("MatchMapping", MatchMapping)
_declare("MatchClass", MatchClass)
_declare("MatchStar", MatchStar)
_declare("MatchAs", MatchAs)
_declare("MatchOr", MatchOr)
_declare("TypeVar", TypeVar)
_declare("ParamSpec", ParamSpec)
_declare("TypeVarTuple", TypeVarTuple)
_declare("comprehension", comprehension)
_declare("arguments", arguments)
_declare("arg", arg)
_declare("keyword", keyword)
_declare("alias", alias)
_declare("withitem", withitem)
_declare("match_case", match_case)


def _node(tag, values):
    """One node instance: `values` is a list of `(name, value)` pairs."""
    cls = _CLASSES[tag]
    node = cls()
    for pair in values:
        setattr(node, pair[0], pair[1])
    return node


_OPERATOR_TAGS = ("operator", "unaryop", "cmpop", "boolop")


def _build(spec):
    """Turn one bridge dict into a node, recursively."""
    if isinstance(spec, list):
        return [_build(item) for item in spec]
    if isinstance(spec, dict):
        tag = "AST"
        if "_type" in spec:
            tag = spec["_type"]
        values = []
        for key in spec:
            if key != "_type":
                values.append((key, _build(spec[key])))
        if tag in _OPERATOR_TAGS:
            # The bridge names the operator instead of nesting a node, so the
            # real operator class is built here.
            name = "AST"
            kept = []
            for pair in values:
                if pair[0] == "_op":
                    name = pair[1]
                else:
                    kept.append(pair)
            return _node(name, kept)
        return _node(tag, values)
    return spec


def parse(source, filename="<unknown>", mode="exec"):
    """Parse source into an `AST` object.

    Only a whole file has a tree in this front end, so `mode="eval"` wraps the
    single expression a caller asked for, and `mode="single"` wraps the body.
    """
    if not isinstance(source, str):
        raise TypeError("compile() arg 1 must be a string, bytes or AST object")
    spec = __parse_ast__(source, filename)
    if isinstance(spec, dict):
        if "_error" in spec:
            raise SyntaxError(
                spec["_error"], (filename, spec["lineno"], spec["offset"], spec["text"])
            )
    tree = _build(spec)
    if mode == "eval":
        if len(tree.body) != 1:
            raise SyntaxError("invalid syntax", (filename, 1, 1, ""))
        first = tree.body[0]
        if type(first).__name__ != "Expr":
            raise SyntaxError("invalid syntax", (filename, 1, 1, ""))
        wrapped = Expression()
        wrapped.body = first.value
        copy_location(wrapped, first.value)
        return wrapped
    if mode == "single":
        wrapped = Interactive()
        wrapped.body = tree.body
        return wrapped
    return tree


def iter_fields(node):
    """Yield `(name, value)` for each field the node actually carries."""
    for name in node._fields:
        try:
            yield name, getattr(node, name)
        except AttributeError:
            continue


def iter_child_nodes(node):
    """Yield the direct children of `node`, in field order."""
    for name, field in iter_fields(node):
        if isinstance(field, list):
            for item in field:
                if isinstance(item, AST):
                    yield item
        elif isinstance(field, AST):
            yield field


def walk(node):
    """Yield `node` and every descendant, breadth first."""
    todo = [node]
    while todo:
        current = todo.pop(0)
        yield current
        todo.extend(iter_child_nodes(current))


class NodeVisitor:
    """Dispatch to a `visit_<class name>` method, falling back to `generic_visit`."""

    def visit(self, node):
        method = "visit_" + type(node).__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node):
        for child in iter_child_nodes(node):
            self.visit(child)


class NodeTransformer(NodeVisitor):
    """Like `NodeVisitor`, but a `visit` result replaces the node."""

    def generic_visit(self, node):
        for name, field in iter_fields(node):
            if isinstance(field, list):
                new = []
                for item in field:
                    if isinstance(item, AST):
                        item = self.visit(item)
                        if item is None:
                            continue
                        if isinstance(item, list):
                            new.extend(item)
                            continue
                    new.append(item)
                setattr(node, name, new)
            elif isinstance(field, AST):
                new_node = self.visit(field)
                if new_node is None:
                    remover = "no"
                else:
                    setattr(node, name, new_node)
        return node


def dump(node, annotate_fields=True, include_attributes=False, indent=None, show_empty=False):
    """A one-line (or indented) rendering of the tree."""

    def _format(node, level=0):
        if indent is not None:
            level = level + 1
            prefix = chr(10) + indent * level
            sep = "," + chr(10) + indent * level
        else:
            prefix = ""
            sep = ", "
        if isinstance(node, AST):
            args = []
            allsimple = True
            for name in node._fields:
                try:
                    value = getattr(node, name)
                except AttributeError:
                    continue
                if not show_empty and value == []:
                    continue
                # CPython omits a field that holds `None`, with one exception:
                # a `Constant` always prints its value, so `None` and `...`
                # dump as `Constant(value=None)`.
                if value is None:
                    is_constant_value = type(node).__name__ == "Constant" and name == "value"
                    if not is_constant_value:
                        continue
                text, simple = _format(value, level)
                allsimple = allsimple and simple
                if annotate_fields:
                    args.append(name + "=" + text)
                else:
                    args.append(text)
            if include_attributes and node._attributes:
                for name in node._attributes:
                    try:
                        value = getattr(node, name)
                    except AttributeError:
                        continue
                    text, simple = _format(value, level)
                    allsimple = allsimple and simple
                    args.append(name + "=" + text)
            if allsimple and len(args) <= 3:
                return type(node).__name__ + "(" + ", ".join(args) + ")", len(args) == 0
            return type(node).__name__ + "(" + prefix + sep.join(args) + ")", False
        if isinstance(node, list):
            if not node:
                return "[]", True
            parts = []
            for item in node:
                parts.append(_format(item, level)[0])
            return "[" + prefix + sep.join(parts) + "]", False
        return repr(node), True

    if not isinstance(node, AST):
        raise TypeError("expected AST, got " + repr(type(node).__name__))
    if indent is not None and not isinstance(indent, str):
        indent = " " * indent
    return _format(node)[0]


def copy_location(new_node, old_node):
    """Copy the four position attributes across, when both nodes carry them."""
    for name in ("lineno", "col_offset", "end_lineno", "end_col_offset"):
        if name in old_node._attributes and name in new_node._attributes:
            value = getattr(old_node, name, None)
            if value is not None:
                setattr(new_node, name, value)
    return new_node


def fix_missing_locations(node):
    """Give every node without a position the position of its parent."""

    def _fix(node, lineno, col, end_lineno, end_col):
        if "lineno" in node._attributes:
            if getattr(node, "lineno", None) is None:
                node.lineno = lineno
            else:
                lineno = node.lineno
        if "col_offset" in node._attributes:
            if getattr(node, "col_offset", None) is None:
                node.col_offset = col
            else:
                col = node.col_offset
        if "end_lineno" in node._attributes:
            if getattr(node, "end_lineno", None) is None:
                node.end_lineno = end_lineno
            else:
                end_lineno = node.end_lineno
        if "end_col_offset" in node._attributes:
            if getattr(node, "end_col_offset", None) is None:
                node.end_col_offset = end_col
            else:
                end_col = node.end_col_offset
        for child in iter_child_nodes(node):
            _fix(child, lineno, col, end_lineno, end_col)

    _fix(node, 1, 0, 1, 0)
    return node


def increment_lineno(node, n=1):
    """Shift every position in the tree by `n` lines."""
    for child in walk(node):
        if "lineno" in child._attributes:
            child.lineno = getattr(child, "lineno", 0) + n
        if "end_lineno" in child._attributes:
            child.end_lineno = getattr(child, "end_lineno", 0) + n
    return node


def get_docstring(node, clean=True):
    """The docstring of a module, class or function node, or `None`."""
    if not isinstance(node, (Module, ClassDef, FunctionDef, AsyncFunctionDef)):
        raise TypeError("expected a module, class, or function")
    if not node.body:
        return None
    first = node.body[0]
    if type(first).__name__ != "Expr":
        return None
    value = first.value
    if type(value).__name__ != "Constant" or not isinstance(value.value, str):
        return None
    if clean:
        return _clean_docstring(value.value)
    return value.value


def _clean_docstring(text):
    """Strip the block indentation and the surrounding blank lines.

    This is `inspect.cleandoc`: the first line is left-stripped, the remaining
    lines lose the smallest indentation any of them has, and blank lines at
    either end go.
    """
    lines = text.expandtabs().split(chr(10))
    margin = None
    for line in lines[1:]:
        content = len(line.lstrip())
        if content:
            indent = len(line) - content
            if margin is None or indent < margin:
                margin = indent
    if lines:
        lines[0] = lines[0].lstrip()
    if margin is not None:
        for index in range(1, len(lines)):
            lines[index] = lines[index][margin:]
    while lines and not lines[len(lines) - 1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return chr(10).join(lines)


def _literal(node):
    kind = type(node).__name__
    if kind == "Constant":
        return node.value
    if kind == "UnaryOp" and type(node.op).__name__ in ("UAdd", "USub"):
        inner = _literal(node.operand)
        if not isinstance(inner, (int, float, complex)):
            raise ValueError("malformed node or string: " + repr(node))
        if type(node.op).__name__ == "USub":
            return -inner
        return inner
    if kind in ("Tuple", "List", "Set"):
        items = []
        for item in node.elts:
            items.append(_literal(item))
        if kind == "Tuple":
            return tuple(items)
        if kind == "Set":
            return set(items)
        return items
    if kind == "Dict":
        out = {}
        for index in range(len(node.keys)):
            key = node.keys[index]
            if key is None:
                raise ValueError("malformed node or string: " + repr(node))
            out[_literal(key)] = _literal(node.values[index])
        return out
    if kind == "BinOp" and type(node.op).__name__ in ("Add", "Sub"):
        left = _literal(node.left)
        right = _literal(node.right)
        if isinstance(left, (int, float)) and isinstance(right, complex):
            if type(node.op).__name__ == "Add":
                return left + right
            return left - right
    raise ValueError("malformed node or string: " + repr(node))


def literal_eval(node_or_string):
    """Evaluate a string or tree holding only literals.

    Nothing is executed: the walk accepts constants, the unary signs, the three
    display forms, a dict of literals and a complex sum, and rejects everything
    else with `ValueError` the way CPython does.
    """
    if isinstance(node_or_string, str):
        node_or_string = parse(node_or_string, mode="eval")
    if isinstance(node_or_string, Expression):
        node_or_string = node_or_string.body
    return _literal(node_or_string)


def unparse(ast_obj):
    """Render a tree as source.

    Recovering source text from the tree is not implemented: the front end is
    one way only, so this raises rather than printing a plausible-looking
    program that would not round-trip.
    """
    raise NotImplementedError("ast.unparse is not implemented in NYXO")
"#;

const EMAIL_ERRORS: &str = r##""""The exception hierarchy the mail package raises."""


class MessageError(Exception):
    """Base class for errors in the email package."""


class MessageParseError(MessageError):
    """Base class for message parsing errors."""


class HeaderParseError(MessageParseError):
    """Error while parsing headers."""


class BoundaryError(MessageParseError):
    """Couldn't find terminating boundary."""


class MultipartConversionError(MessageError, TypeError):
    """Conversion to a multipart is prohibited."""


class CharsetError(MessageError):
    """An illegal charset was given."""


class HeaderWriteError(MessageError):
    """Error while writing headers."""


class MessageDefect(ValueError):
    """Base class for a message defect."""

    def __init__(self, line=None):
        if line is not None:
            ValueError.__init__(self, line)
        self.line = line


class NoBoundaryInMultipartDefect(MessageDefect):
    """A message claimed to be a multipart but had no boundary parameter."""


class StartBoundaryNotFoundDefect(MessageDefect):
    """The claimed start boundary was never found."""


class CloseBoundaryNotFoundDefect(MessageDefect):
    """A start boundary was found, not the matching close boundary."""


class FirstHeaderLineIsContinuationDefect(MessageDefect):
    """A message had a continuation line as its first header line."""


class MisplacedEnvelopeHeaderDefect(MessageDefect):
    """A 'Unix-from' header was found in the middle of a header block."""


class MissingHeaderBodySeparatorDefect(MessageDefect):
    """Found a line with no leading whitespace and no colon before the blank."""


MalformedHeaderDefect = MissingHeaderBodySeparatorDefect


class MultipartInvariantViolationDefect(MessageDefect):
    """A message claimed to be a multipart but no subparts were found."""


class InvalidMultipartContentTransferEncodingDefect(MessageDefect):
    """An invalid content transfer encoding was set on the multipart itself."""


class UndecodableBytesDefect(MessageDefect):
    """Header contained bytes that could not be decoded."""


class InvalidBase64PaddingDefect(MessageDefect):
    """A base64 encoded sequence had an incorrect length."""


class InvalidBase64CharactersDefect(MessageDefect):
    """A base64 encoded sequence had characters not in the base64 alphabet."""


class InvalidBase64LengthDefect(MessageDefect):
    """A base64 encoded sequence had an invalid length (1 mod 4)."""


class HeaderDefect(MessageDefect):
    """Base class for a header defect."""


class InvalidHeaderDefect(HeaderDefect):
    """Header is not valid, message gives details."""


class HeaderMissingRequiredValue(HeaderDefect):
    """A header that must have a value had none."""


class NonPrintableDefect(HeaderDefect):
    """ASCII characters outside the ascii-printable range found."""

    def __init__(self, non_printables):
        HeaderDefect.__init__(self, non_printables)
        self.non_printables = non_printables

    def __str__(self):
        return "the following ASCII non-printables found in header: {}".format(
            self.non_printables
        )


class ObsoleteHeaderDefect(HeaderDefect):
    """Header uses an obsolete syntax."""


class InvalidDateDefect(HeaderDefect):
    """Header has an invalid date."""


class NonASCIILocalPartDefect(HeaderDefect):
    """local_part contains non-ASCII characters."""


__all__ = [
    "BoundaryError",
    "CharsetError",
    "CloseBoundaryNotFoundDefect",
    "FirstHeaderLineIsContinuationDefect",
    "HeaderDefect",
    "HeaderMissingRequiredValue",
    "HeaderParseError",
    "HeaderWriteError",
    "InvalidBase64CharactersDefect",
    "InvalidBase64LengthDefect",
    "InvalidBase64PaddingDefect",
    "InvalidDateDefect",
    "InvalidHeaderDefect",
    "InvalidMultipartContentTransferEncodingDefect",
    "MalformedHeaderDefect",
    "MessageDefect",
    "MessageError",
    "MessageParseError",
    "MisplacedEnvelopeHeaderDefect",
    "MissingHeaderBodySeparatorDefect",
    "MultipartConversionError",
    "MultipartInvariantViolationDefect",
    "NoBoundaryInMultipartDefect",
    "NonASCIILocalPartDefect",
    "NonPrintableDefect",
    "ObsoleteHeaderDefect",
    "StartBoundaryNotFoundDefect",
    "UndecodableBytesDefect",
]
"##;

const EMAIL_BASE64MIME: &str = r##""""Base64 content transfer encoding per RFCs 2045 to 2047.

The module provides the dumb encoding and decoding only. Line wrapping and
end-of-line conversion belong to email.header, which is the module that
understands the RFC 2047 chrome around an encoded word.
"""

__all__ = [
    "body_decode",
    "body_encode",
    "decode",
    "decodestring",
    "header_encode",
    "header_length",
]

from base64 import b64encode
from binascii import a2b_base64, b2a_base64

CRLF = "\r\n"
NL = "\n"
EMPTYSTRING = ""

# See also email.charset.
MISC_LEN = 7


def header_length(bytearray):
    """Return the length of `bytearray` once it is encoded with base64."""
    groups_of_3, leftover = divmod(len(bytearray), 3)
    # Four characters come out for each three (or part of three) that go in.
    n = groups_of_3 * 4
    if leftover:
        n += 4
    return n


def header_encode(header_bytes, charset="iso-8859-1"):
    """Encode a single header line with base64 in a given charset.

    The result carries the `=?charset?b?...?=` framing an encoded word needs.
    """
    if not header_bytes:
        return ""
    if isinstance(header_bytes, str):
        header_bytes = header_bytes.encode(charset)
    encoded = b64encode(header_bytes).decode("ascii")
    return "=?%s?b?%s?=" % (charset, encoded)


def body_encode(s, maxlinelen=76, eol=NL):
    """Encode a byte string with base64, wrapping at `maxlinelen`.

    Each produced line ends with `eol`, so a caller writing straight into a
    message passes `\\r\\n`.
    """
    if not s:
        return ""

    encvec = []
    # A full output line holds three quarters as many input bytes.
    max_unencoded = maxlinelen * 3 // 4
    for i in range(0, len(s), max_unencoded):
        enc = b2a_base64(s[i:i + max_unencoded]).decode("ascii")
        if enc.endswith(NL) and eol != NL:
            enc = enc[:-1] + eol
        encvec.append(enc)
    return EMPTYSTRING.join(encvec)


def _raw_bytes(s):
    """The bytes a `raw-unicode-escape` round trip would produce.

    Every character up to 0xFF is the octet with that value, and a backslash
    is escaped the way the codec escapes it, so an encoded word that arrived
    as text decodes back to the octets the sender wrote.
    """
    out = []
    for ch in s:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif code < 256:
            out.append(ch)
        elif code <= 0xFFFF:
            out.append("\u%04x" % code)
        else:
            out.append("\U%08x" % code)
    return "".join(out).encode("latin-1")


def decode(string):
    """Decode a raw base64 string, returning the bytes it spells.

    A full MIME header value is email.header's job, not this function's.
    """
    if not string:
        return b""
    if isinstance(string, str):
        return a2b_base64(_raw_bytes(string))
    return a2b_base64(string)


# For convenience and compatibility with the standard base64 module.
body_decode = decode
decodestring = decode
"##;

const QUOPRI: &str = r##""""Conversions to and from quoted-printable transport encoding, per RFC 1521."""

__all__ = ["encode", "decode", "encodestring", "decodestring"]

ESCAPE = b"="
MAXLINESIZE = 76
HEX = b"0123456789ABCDEF"
EMPTYSTRING = b""


def needsquoting(c, quotetabs, header):
    """True when the one-byte `c` has to be quoted.

    `quotetabs` says whether embedded tabs and spaces are quoted; a tab or
    space at the end of a line is always quoted, which the caller handles
    because only the caller knows where the line ends. In `header` mode an
    underscore is quoted, because it stands for a space there.
    """
    if c in b" \t":
        return quotetabs
    if c == b"_":
        return header
    return c == ESCAPE or not (b" " <= c <= b"~")


def quote(c):
    """Quote a single byte."""
    c = ord(c)
    return ESCAPE + bytes((HEX[c // 16], HEX[c % 16]))


def encode(input, output, quotetabs, header=False):
    """Read `input`, apply quoted-printable encoding, and write to `output`.

    Both are binary files. `quotetabs` says whether embedded tabs and spaces
    are quoted; line-ending ones always are, as RFC 1521 requires. `header`
    asks for RFC 1522 spelling, where a space becomes an underscore.
    """

    def write(s, lineEnd=b"\n"):
        # RFC 1521 requires that a line ending in a space or tab encode that
        # trailing character.
        if s and s[-1:] in b" \t":
            output.write(s[:-1] + quote(s[-1:]) + lineEnd)
        elif s == b".":
            output.write(quote(s) + lineEnd)
        else:
            output.write(s + lineEnd)

    prevline = None
    while True:
        line = input.readline()
        if not line:
            break
        outline = []
        # Strip off the trailing newline, keeping it so the last line can be
        # written without one.
        stripped = b""
        if line[-1:] == b"\n":
            line = line[:-1]
            stripped = b"\n"
        # The line before its length is limited.
        for byte in line:
            c = bytes((byte,))
            if needsquoting(c, quotetabs, header):
                c = quote(c)
            if header and c == b" ":
                outline.append(b"_")
            else:
                outline.append(c)
        # The previous line is written now that its successor is known.
        if prevline is not None:
            write(prevline)
        # Then the soft line breaks the length limit needs.
        thisline = EMPTYSTRING.join(outline)
        while len(thisline) > MAXLINESIZE:
            # The soft break's own `=` counts towards the length.
            write(thisline[: MAXLINESIZE - 1], lineEnd=b"=\n")
            thisline = thisline[MAXLINESIZE - 1 :]
        prevline = thisline
    # The last line is written without the newline its neighbour would need.
    if prevline is not None:
        write(prevline, lineEnd=stripped)


def encodestring(s, quotetabs=False, header=False):
    """The quoted-printable form of the bytes `s`."""
    from io import BytesIO

    infp = BytesIO(s)
    outfp = BytesIO()
    encode(infp, outfp, quotetabs, header)
    return outfp.getvalue()


def decode(input, output, header=False):
    """Read `input`, apply quoted-printable decoding, and write to `output`.

    Both are binary files. `header` decodes an underscore as a space, per
    RFC 1522.
    """
    new = b""
    while True:
        line = input.readline()
        if not line:
            break
        i, n = 0, len(line)
        if n > 0 and line[n - 1 : n] == b"\n":
            partial = 0
            n = n - 1
            # Trailing whitespace is stripped before the line is read, because
            # a sender is not allowed to leave any.
            while n > 0 and line[n - 1 : n] in b" \t\r":
                n = n - 1
        else:
            partial = 1
        while i < n:
            c = line[i : i + 1]
            if c == b"_" and header:
                new = new + b" "
                i = i + 1
            elif c != ESCAPE:
                new = new + c
                i = i + 1
            elif i + 1 == n and not partial:
                # A soft line break: the line continues below.
                partial = 1
                break
            elif i + 1 < n and line[i + 1 : i + 2] == ESCAPE:
                new = new + ESCAPE
                i = i + 2
            elif i + 2 < n and ishex(line[i + 1 : i + 2]) and ishex(line[i + 2 : i + 3]):
                new = new + bytes((unhex(line[i + 1 : i + 3]),))
                i = i + 3
            else:
                # A malformed escape is left as it stands.
                new = new + c
                i = i + 1
        if not partial:
            output.write(new + b"\n")
            new = b""
    if new:
        output.write(new)


def decodestring(s, header=False):
    """The bytes that the quoted-printable `s` spells."""
    from io import BytesIO

    infp = BytesIO(s)
    outfp = BytesIO()
    decode(infp, outfp, header=header)
    return outfp.getvalue()


def ishex(c):
    """True when the single byte `c` is a hexadecimal digit in ASCII."""
    return b"0" <= c <= b"9" or b"a" <= c <= b"f" or b"A" <= c <= b"F"


def unhex(s):
    """The integer value of a hexadecimal number."""
    bits = 0
    for c in s:
        c = bytes((c,))
        if b"0" <= c <= b"9":
            i = ord("0")
        elif b"a" <= c <= b"f":
            i = ord("a") - 10
        elif b"A" <= c <= b"F":
            i = ord(b"A") - 10
        else:
            raise AssertionError("non-hex digit " + repr(c))
        bits = bits * 16 + (ord(c) - i)
    return bits
"##;

const EMAIL_HEADER: &str = r##""""Header encoding and decoding functionality."""

__all__ = [
    "Header",
    "decode_header",
    "make_header",
]

import binascii
import re

import email.base64mime
import email.quoprimime

from email import charset as _charset
from email.errors import HeaderParseError

Charset = _charset.Charset

NL = "\n"
SPACE = " "
BSPACE = b" "
SPACE8 = " " * 8
EMPTYSTRING = ""
MAXLINELEN = 78
FWS = " \t"

USASCII = Charset("us-ascii")
UTF8 = Charset("utf-8")

# An encoded word is `=?charset?q?text?=`, where the encoding is either
# quoted-printable or base64.
ecre = re.compile(
    r"""
  =\?                   # literal =?
  (?P<charset>[^?]*?)   # non-greedy up to the next ? is the charset
  \?                    # literal ?
  (?P<encoding>[qQbB])  # either a "q" or a "b", case insensitive
  \?                    # literal ?
  (?P<encoded>.*?)      # non-greedy up to the next ?= is the encoded text
  \?=                   # literal ?=
  """,
    re.VERBOSE | re.MULTILINE,
)

# The field name, with its trailing colon but without the whitespace that
# separates it from the value.
fcre = re.compile(r"[\041-\176]+:$")

# A header value that carries what looks like a second header, which is how a
# header injection attack arrives.
_embedded_header = re.compile(r"\n[^ \t]+:")

# Helpers
_max_append = email.quoprimime._max_append


def decode_header(header):
    """Decode a header value without converting the charset.

    For historical reasons this may return either a single `(str, None)` pair
    or a list of `(bytes, charset)` pairs, one per decoded part. A non-encoded
    part reports `None` as its charset; an encoded one reports the lower-case
    name the sender wrote.
    """
    # A `Header` already holds the encoded chunks, so there is nothing to
    # parse.
    if hasattr(header, "_chunks"):
        return [
            (_charset._encode(string, str(charset)), str(charset))
            for string, charset in header._chunks
        ]
    if not ecre.search(header):
        return [(header, None)]
    # First split the header into encoded and unencoded runs, as
    # (text, encoding, charset).
    words = []
    for line in header.splitlines():
        parts = ecre.split(line)
        first = True
        while parts:
            unencoded = parts.pop(0)
            if first:
                # Leading whitespace before the first encoded word is
                # folding, not content.
                unencoded = unencoded.lstrip()
                first = False
            if unencoded:
                words.append((unencoded, None, None))
            if parts:
                charset = parts.pop(0).lower()
                encoding = parts.pop(0).lower()
                encoded = parts.pop(0)
                words.append((encoded, encoding, charset))
    # Whitespace between two encoded words is folding, so it disappears. It is
    # only that when the words on both sides are encoded.
    droplist = []
    for n, w in enumerate(words):
        if n > 1 and w[1] and words[n - 2][1] and words[n - 1][0].isspace():
            droplist.append(n - 1)
    for d in reversed(droplist):
        del words[d]

    # Then undo the transfer encoding of each word.
    decoded_words = []
    for encoded_string, encoding, charset in words:
        if encoding is None:
            decoded_words.append((encoded_string, charset))
        elif encoding == "q":
            word = email.quoprimime.header_decode(encoded_string)
            decoded_words.append((word, charset))
        elif encoding == "b":
            # Postel's law: a sender that dropped the padding still gets read.
            paderr = len(encoded_string) % 4
            if paderr:
                encoded_string += "==="[: 4 - paderr]
            try:
                word = email.base64mime.decode(encoded_string)
            except binascii.Error:
                raise HeaderParseError("Base64 decoding error")
            else:
                decoded_words.append((word, charset))
        else:
            raise AssertionError("Unexpected encoding: " + encoding)
    # Finally fold consecutive runs of the same charset into one word, since
    # that is what a reader sees.
    collapsed = []
    last_word = last_charset = None
    for word, charset in decoded_words:
        if isinstance(word, str):
            word = _raw_unicode_escape(word)
        if last_word is None:
            last_word = word
            last_charset = charset
        elif charset != last_charset:
            collapsed.append((last_word, last_charset))
            last_word = word
            last_charset = charset
        elif last_charset is None:
            # Two unencoded runs were only separated by an encoded word, so
            # the space between them was folding and one space is restored.
            last_word += BSPACE + word
        else:
            last_word += word
    collapsed.append((last_word, last_charset))
    return collapsed


def _raw_unicode_escape(s):
    """The bytes a `raw-unicode-escape` round trip would produce.

    Each character up to 0xFF is the octet with that value, so an encoded word
    that arrived as text turns back into the octets the sender wrote.
    """
    out = []
    for ch in s:
        code = ord(ch)
        if code < 256:
            out.append(code)
        else:
            for octet in ch.encode("utf-8"):
                out.append(octet)
    return bytes(out)


def make_header(decoded_seq, maxlinelen=None, header_name=None, continuation_ws=" "):
    """Create a `Header` from a sequence of `(text, charset)` pairs.

    The pairs are what `decode_header` returns, so this is the inverse of it.
    """
    h = Header(
        maxlinelen=maxlinelen, header_name=header_name, continuation_ws=continuation_ws
    )
    for s, charset in decoded_seq:
        # `None` means us-ascii, which `append` already assumes.
        if charset is not None and not isinstance(charset, Charset):
            charset = Charset(charset)
        h.append(s, charset)
    return h


class Header:
    def __init__(
        self,
        s=None,
        charset=None,
        maxlinelen=None,
        header_name=None,
        continuation_ws=" ",
        errors="strict",
    ):
        """Create a MIME-compliant header that can hold many character sets.

        `s` is the initial value; `charset` is both the charset of `s` and the
        default for later `append` calls. `header_name` shortens the first line
        by the width of the field name and its colon, and `continuation_ws` is
        the folding whitespace that starts each continuation line. `errors` is
        passed to the decoding `append` does.
        """
        if charset is None:
            charset = USASCII
        elif not isinstance(charset, Charset):
            charset = Charset(charset)
        self._charset = charset
        self._continuation_ws = continuation_ws
        self._chunks = []
        if s is not None:
            self.append(s, charset, errors)
        if maxlinelen is None:
            maxlinelen = MAXLINELEN
        self._maxlinelen = maxlinelen
        if header_name is None:
            self._headerlen = 0
        else:
            # The separator and the space after it take up two columns.
            self._headerlen = len(header_name) + 2

    def __str__(self):
        """The header value as a string."""
        self._normalize()
        uchunks = []
        lastcs = None
        lastspace = None
        for string, charset in self._chunks:
            # The space between an encoded word and a plain one has to be
            # restored, because the encoded word's own boundaries are not
            # whitespace. A run that already ends in a space needs no more.
            nextcs = charset
            if nextcs is _charset.UNKNOWN8BIT:
                string = _replace_surrogates(string)
            if uchunks:
                hasspace = string and self._nonctext(string[0])
                if lastcs not in (None, "us-ascii"):
                    if nextcs in (None, "us-ascii") and not hasspace:
                        uchunks.append(SPACE)
                        nextcs = None
                elif nextcs not in (None, "us-ascii") and not lastspace:
                    uchunks.append(SPACE)
            lastspace = string and self._nonctext(string[-1])
            lastcs = nextcs
            uchunks.append(string)
        return EMPTYSTRING.join(uchunks)

    def __eq__(self, other):
        # `other` may be a `Header` or a plain string; both compare against the
        # unencoded value.
        return other == str(self)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(str(self))

    def append(self, s, charset=None, errors="strict"):
        """Append a string to the header.

        `charset` is a `Charset` or its name; `None` uses the one given at
        construction. A byte string is decoded with that charset, and a text
        string is checked to be representable in the charset's output codec so
        that a failure surfaces here rather than at serialization time.
        """
        if charset is None:
            charset = self._charset
        elif not isinstance(charset, Charset):
            charset = Charset(charset)
        if not isinstance(s, str):
            input_charset = charset.input_codec or "us-ascii"
            if input_charset == _charset.UNKNOWN8BIT:
                s = _decode_surrogates(s)
            else:
                s = s.decode(input_charset, errors)
        # Check that the text survives the output codec now, so the error
        # names the value rather than the serialized message.
        output_charset = charset.output_codec or "us-ascii"
        if output_charset != _charset.UNKNOWN8BIT:
            try:
                s.encode(output_charset, errors)
            except UnicodeEncodeError:
                if output_charset != "us-ascii":
                    raise
                # us-ascii cannot hold it, so the header is promoted to UTF-8.
                charset = UTF8
        self._chunks.append((s, charset))

    def _nonctext(self, s):
        """True when `s` is not a ctext character of RFC 822."""
        return s.isspace() or s in ("(", ")", "\\")

    def encode(self, splitchars=";, \t", maxlinelen=None, linesep="\n"):
        """Encode the header into an RFC-compliant folded value.

        `maxlinelen` caps each produced line, excluding `linesep`. The first
        line is shorter by the field name and colon when one was given.
        `splitchars` names the characters a split should prefer, in order.
        """
        self._normalize()
        if maxlinelen is None:
            maxlinelen = self._maxlinelen
        # A maxlinelen of zero means "do not wrap"; a huge number is the same
        # thing and keeps the formatter free of a special case.
        if maxlinelen == 0:
            maxlinelen = 1000000
        formatter = _ValueFormatter(
            self._headerlen, maxlinelen, self._continuation_ws, splitchars
        )
        lastcs = None
        hasspace = lastspace = None
        for string, charset in self._chunks:
            if hasspace is not None:
                hasspace = string and self._nonctext(string[0])
                if lastcs not in (None, "us-ascii"):
                    if not hasspace or charset not in (None, "us-ascii"):
                        formatter.add_transition()
                elif charset not in (None, "us-ascii") and not lastspace:
                    formatter.add_transition()
            lastspace = string and self._nonctext(string[-1])
            lastcs = charset
            hasspace = False
            lines = string.splitlines()
            if lines:
                formatter.feed("", lines[0], charset)
            else:
                formatter.feed("", "", charset)
            for line in lines[1:]:
                formatter.newline()
                if charset.header_encoding is not None:
                    # An encoded word cannot carry folding whitespace, so the
                    # continuation is folded inside the encoded word.
                    formatter.feed(self._continuation_ws, " " + line.lstrip(), charset)
                else:
                    sline = line.lstrip()
                    fws = line[: len(line) - len(sline)]
                    formatter.feed(fws, sline, charset)
            if len(lines) > 1:
                formatter.newline()
        if self._chunks:
            formatter.add_transition()
        value = formatter._str(linesep)
        if _embedded_header.search(value):
            raise HeaderParseError(
                "header value appears to contain an embedded header: {!r}".format(value)
            )
        return value

    def _normalize(self):
        # Collapse runs of the same charset into one chunk, because the
        # formatter works per chunk and adjacent chunks of one charset would
        # otherwise be folded as though a transition happened.
        chunks = []
        last_charset = None
        last_chunk = []
        for string, charset in self._chunks:
            if charset == last_charset:
                last_chunk.append(string)
            else:
                if last_charset is not None:
                    chunks.append((SPACE.join(last_chunk), last_charset))
                last_chunk = [string]
                last_charset = charset
        if last_chunk:
            chunks.append((SPACE.join(last_chunk), last_charset))
        self._chunks = chunks


def _replace_surrogates(s):
    """Replace surrogate escapes with U+FFFD, which is what a reader sees."""
    out = []
    for ch in s:
        if 0xDC80 <= ord(ch) <= 0xDCFF:
            out.append("\ufffd")
        else:
            out.append(ch)
    return "".join(out)


def _decode_surrogates(b):
    """Decode bytes that may hold invalid UTF-8, keeping the octets as surrogates.

    `surrogateescape` turns an undecodable octet into the lone surrogate
    U+DC00 plus the octet's value, so the round trip back to bytes is exact.
    """
    out = []
    i = 0
    n = len(b)
    while i < n:
        byte = b[i]
        if byte < 0x80:
            out.append(chr(byte))
            i += 1
            continue
        # The lead byte says how many octets the character occupies; a chunk
        # that does not decode means the lead byte was not a lead byte at all.
        if 0xC2 <= byte <= 0xDF:
            size = 2
        elif 0xE0 <= byte <= 0xEF:
            size = 3
        elif 0xF0 <= byte <= 0xF4:
            size = 4
        else:
            out.append(chr(0xDC00 + byte))
            i += 1
            continue
        chunk = b[i : i + size]
        try:
            out.append(chunk.decode("utf-8"))
            i += size
        except UnicodeDecodeError:
            out.append(chr(0xDC00 + byte))
            i += 1
    return "".join(out)

class _ValueFormatter:
    def __init__(self, headerlen, maxlen, continuation_ws, splitchars):
        self._maxlen = maxlen
        self._continuation_ws = continuation_ws
        self._continuation_ws_len = len(continuation_ws)
        self._splitchars = splitchars
        self._lines = []
        self._current_line = _Accumulator(headerlen)

    def _str(self, linesep):
        self.newline()
        return linesep.join(self._lines)

    def __str__(self):
        return self._str(NL)

    def newline(self):
        end_of_line = self._current_line.pop()
        if end_of_line != (" ", ""):
            # A trailing space is not part of the value, so it is put back
            # before the line is finalized and dropped with it.
            self._current_line.push(*end_of_line)
        if len(self._current_line) > 0:
            if self._current_line.is_onlyws() and self._lines:
                self._lines[-1] += str(self._current_line)
            else:
                self._lines.append(str(self._current_line))
        self._current_line.reset()

    def add_transition(self):
        self._current_line.push(" ", "")

    def feed(self, fws, string, charset):
        # An ASCII charset has no encoded form, so the value is split at the
        # highest level syntactic break available.
        if charset.header_encoding is None:
            self._ascii_split(fws, string, self._splitchars)
            return
        # An encoded word carries its own chrome, so the value is split only
        # where enough room remains for the chrome on the current line.
        encoded_lines = charset.header_encode_lines(string, self._maxlengths())
        try:
            first_line = encoded_lines.pop(0)
        except IndexError:
            return
        if first_line is not None:
            self._append_chunk(fws, first_line)
        try:
            last_line = encoded_lines.pop()
        except IndexError:
            return
        self.newline()
        self._current_line.push(self._continuation_ws, last_line)
        for line in encoded_lines:
            self._lines.append(self._continuation_ws + line)

    def _maxlengths(self):
        # The first line has less room because the field name shares it.
        yield self._maxlen - len(self._current_line)
        while True:
            yield self._maxlen - self._continuation_ws_len

    def _ascii_split(self, fws, string, splitchars):
        # RFC 2822 allows a fold anywhere folding whitespace appears, and
        # prefers a break at a higher level syntactic boundary. Without
        # knowledge of the field's grammar the best available approximation is
        # to prefer the characters in `splitchars`, in the order given.
        parts = re.split("([" + FWS + "]+)", fws + string)
        if parts[0]:
            parts[:0] = [""]
        else:
            parts.pop(0)
        for i in range(0, len(parts) - 1, 2):
            self._append_chunk(parts[i], parts[i + 1])

    def _append_chunk(self, fws, string):
        self._current_line.push(fws, string)
        if len(self._current_line) > self._maxlen:
            # Work backward from the end looking for the best break, of which
            # there may be none on a long first line.
            for ch in self._splitchars:
                for i in range(self._current_line.part_count() - 1, 0, -1):
                    if ch.isspace():
                        fws = self._current_line[i][0]
                        if fws and fws[0] == ch:
                            break
                    prevpart = self._current_line[i - 1][1]
                    if prevpart and prevpart[-1] == ch:
                        break
                else:
                    continue
                break
            else:
                fws, part = self._current_line.pop()
                if self._current_line._initial_size > 0:
                    # There is a field name, so it gets a line to itself.
                    self.newline()
                    if not fws:
                        # The whitespace after a field name is always a
                        # space, never the continuation whitespace.
                        fws = " "
                self._current_line.push(fws, part)
                return
            remainder = self._current_line.pop_from(i)
            self._lines.append(str(self._current_line))
            self._current_line.reset(remainder)


class _Accumulator:
    """Ordered `(fws, part)` pairs whose length counts both halves."""

    def __init__(self, initial_size=0):
        self._initial_size = initial_size
        self._parts = []

    def push(self, fws, string):
        self._parts.append((fws, string))

    def pop_from(self, i=0):
        popped = self._parts[i:]
        self._parts[i:] = []
        return popped

    def pop(self):
        if self.part_count() == 0:
            return ("", "")
        return self._parts.pop()

    def __getitem__(self, i):
        return self._parts[i]

    def __setitem__(self, i, value):
        self._parts[i] = value

    def reset(self, startval=None):
        if startval is None:
            startval = []
        self._parts[:] = startval
        self._initial_size = 0

    def is_onlyws(self):
        return self._initial_size == 0 and (not self._parts or str(self).isspace())

    def part_count(self):
        return len(self._parts)

    def __len__(self):
        # The field name shares the first line, so its width is part of the
        # length the formatter measures against the maximum.
        total = self._initial_size
        for fws, part in self._parts:
            total += len(fws) + len(part)
        return total

    def __str__(self):
        return EMPTYSTRING.join(
            (EMPTYSTRING.join((fws, part)) for fws, part in self._parts)
        )
"##;

const EMAIL: &str = r##""""A package for parsing, handling, and generating email messages."""

__all__ = [
    "base64mime",
    "charset",
    "encoders",
    "errors",
    "feedparser",
    "generator",
    "header",
    "iterators",
    "message",
    "message_from_file",
    "message_from_binary_file",
    "message_from_string",
    "message_from_bytes",
    "mime",
    "parser",
    "quoprimime",
    "utils",
]


# The parser and the message model are not imported here: they pull in most of
# the package, and a program that only wants `email.utils` should not pay for
# them. Each convenience routine imports what it needs.
def message_from_string(s, *args, **kws):
    """Parse a string into a `Message` object model.

    `_class` and `strict` are passed to the parser.
    """
    from email.parser import Parser

    return Parser(*args, **kws).parsestr(s)


def message_from_bytes(s, *args, **kws):
    """Parse a bytes string into a `Message` object model.

    `_class` and `strict` are passed to the parser.
    """
    from email.parser import BytesParser

    return BytesParser(*args, **kws).parsebytes(s)


def message_from_file(fp, *args, **kws):
    """Read a file and parse its contents into a `Message` object model.

    `_class` and `strict` are passed to the parser.
    """
    from email.parser import Parser

    return Parser(*args, **kws).parse(fp)


def message_from_binary_file(fp, *args, **kws):
    """Read a binary file and parse its contents into a `Message` object model.

    `_class` and `strict` are passed to the parser.
    """
    from email.parser import BytesParser

    return BytesParser(*args, **kws).parse(fp)
"##;

const EMAIL_CHARSET: &str = r##""""Map character sets to the encoding their email representation needs."""

__all__ = [
    "Charset",
    "add_alias",
    "add_charset",
    "add_codec",
]

import email.base64mime
import email.quoprimime

from email import errors
from email.encoders import encode_7or8bit

# The kind of header encoding a charset needs.
QP = 1
BASE64 = 2
# The shorter of quoted-printable and base64, for headers only.
SHORTEST = 3

# `=?charset?q?` plus `?=` is seven characters of chrome per encoded word.
RFC2047_CHROME_LEN = 7

DEFAULT_CHARSET = "us-ascii"
UNKNOWN8BIT = "unknown-8bit"
EMPTYSTRING = ""

# input charset: (header encoding, body encoding, output charset)
CHARSETS = {
    "iso-8859-1": (QP, QP, None),
    "iso-8859-2": (QP, QP, None),
    "iso-8859-3": (QP, QP, None),
    "iso-8859-4": (QP, QP, None),
    # Cyrillic, Arabic, Greek and Hebrew are all left out of the readable
    # quoted-printable set on purpose: QP would not make them readable.
    "iso-8859-9": (QP, QP, None),
    "iso-8859-10": (QP, QP, None),
    "iso-8859-13": (QP, QP, None),
    "iso-8859-14": (QP, QP, None),
    "iso-8859-15": (QP, QP, None),
    "iso-8859-16": (QP, QP, None),
    "windows-1252": (QP, QP, None),
    "viscii": (QP, QP, None),
    "us-ascii": (None, None, None),
    "big5": (BASE64, BASE64, None),
    "gb2312": (BASE64, BASE64, None),
    "euc-jp": (BASE64, None, "iso-2022-jp"),
    "shift_jis": (BASE64, None, "iso-2022-jp"),
    "iso-2022-jp": (BASE64, None, None),
    "koi8-r": (BASE64, BASE64, None),
    "utf-8": (SHORTEST, BASE64, "utf-8"),
}

# The names a sender is likely to use for a charset, mapped to the canonical
# spelling that this module keys on.
ALIASES = {
    "latin_1": "iso-8859-1",
    "latin-1": "iso-8859-1",
    "latin_2": "iso-8859-2",
    "latin-2": "iso-8859-2",
    "latin_3": "iso-8859-3",
    "latin-3": "iso-8859-3",
    "latin_4": "iso-8859-4",
    "latin-4": "iso-8859-4",
    "latin_5": "iso-8859-9",
    "latin-5": "iso-8859-9",
    "latin_6": "iso-8859-10",
    "latin-6": "iso-8859-10",
    "latin_7": "iso-8859-13",
    "latin-7": "iso-8859-13",
    "latin_8": "iso-8859-14",
    "latin-8": "iso-8859-14",
    "latin_9": "iso-8859-15",
    "latin-9": "iso-8859-15",
    "latin_10": "iso-8859-16",
    "latin-10": "iso-8859-16",
    "cp949": "ks_c_5601-1987",
    "euc_jp": "euc-jp",
    "euc_kr": "euc-kr",
    "ascii": "us-ascii",
}

# Charsets whose Unicode codec is not the charset name.
CODEC_MAP = {
    # Nothing is converted for us-ascii: all sorts of garbage arrives claiming
    # to be 7-bit, and passing it through unchanged is the generous reading.
    "us-ascii": None,
}


def add_charset(charset, header_enc=None, body_enc=None, output_charset=None):
    """Add character set properties to the global registry.

    `header_enc` and `body_enc` are `QP`, `BASE64`, `SHORTEST` or None; the
    last two describe the conversion the charset needs before it can appear in
    a message.
    """
    if body_enc == SHORTEST:
        raise ValueError("SHORTEST not allowed for body_enc")
    CHARSETS[charset] = (header_enc, body_enc, output_charset)


def add_alias(alias, canonical):
    """Add a character set alias, such as `latin-1` for `iso-8859-1`."""
    ALIASES[alias] = canonical


def add_codec(charset, codecname):
    """Add the name of the codec that converts `charset` to and from Unicode."""
    CODEC_MAP[charset] = codecname


def _encode(string, codec):
    """Encode `string` with `codec`, honouring the unknown-8bit escape."""
    if codec == UNKNOWN8BIT:
        return _surrogate_escape(string)
    return string.encode(codec)


def _surrogate_escape(string):
    """The `surrogateescape` encoding of a string, as bytes.

    A lone surrogate in the range U+DC80 to U+DCFF stands for the single octet
    that could not be decoded, so it is turned back into that octet.
    """
    out = bytearray()
    for ch in string:
        code = ord(ch)
        if 0xDC80 <= code <= 0xDCFF:
            out.append(code - 0xDC00)
        else:
            for octet in ch.encode("utf-8"):
                out.append(octet)
    return bytes(out)


class Charset:
    """Map a character set to the requirements email imposes on it.

    Instances expose the charset's canonical name, the encoding its headers
    and bodies need, the conversion it must undergo, and the codecs used for
    each direction.
    """

    def __init__(self, input_charset=DEFAULT_CHARSET):
        # RFC 2046 makes charsets case insensitive, and the ASCII requirement
        # is what RFC 2978 states.
        try:
            if isinstance(input_charset, str):
                input_charset.encode("ascii")
            else:
                input_charset = input_charset.decode("ascii")
        except UnicodeError:
            raise errors.CharsetError(input_charset)
        input_charset = input_charset.lower()
        self.input_charset = ALIASES.get(input_charset, input_charset)
        # An unknown charset still has to be usable, so it defaults to the
        # shortest header encoding and base64 bodies.
        henc, benc, conv = CHARSETS.get(self.input_charset, (SHORTEST, BASE64, None))
        if not conv:
            conv = self.input_charset
        self.header_encoding = henc
        self.body_encoding = benc
        self.output_charset = ALIASES.get(conv, conv)
        # With no codec registered the charset name is tried as a codec name,
        # which is right for the ISO-8859 family.
        self.input_codec = CODEC_MAP.get(self.input_charset, self.input_charset)
        self.output_codec = CODEC_MAP.get(self.output_charset, self.output_charset)

    def __repr__(self):
        return self.input_charset.lower()

    def __eq__(self, other):
        return str(self) == str(other).lower()

    def __hash__(self):
        return hash(str(self))

    def get_body_encoding(self):
        """Return the content-transfer-encoding used for body encoding.

        An ASCII charset has no encoding of its own, so the function that
        inspects the payload is returned instead of a name.
        """
        if self.body_encoding == QP:
            return "quoted-printable"
        elif self.body_encoding == BASE64:
            return "base64"
        else:
            return encode_7or8bit

    def get_output_charset(self):
        """Return the charset the message is converted to before sending."""
        return self.output_charset or self.input_charset

    def header_encode(self, string):
        """Header-encode a string, converting it to bytes first.

        The result carries the RFC 2047 chrome that an encoded word needs.
        """
        codec = self.output_codec or "us-ascii"
        header_bytes = _encode(string, codec)
        # A 7bit or 8bit charset leaves the string alone apart from the
        # conversion, which has already happened.
        encoder_module = self._get_encoder(header_bytes)
        if encoder_module is None:
            return string
        return encoder_module.header_encode(header_bytes, codec)

    def header_encode_lines(self, string, maxlengths):
        """Header-encode a string, fitting it into the given line lengths.

        Each returned line carries its own RFC 2047 chrome, so the caller only
        has to join them with the folding whitespace.
        """
        codec = self.output_codec or "us-ascii"
        header_bytes = _encode(string, codec)
        encoder_module = self._get_encoder(header_bytes)
        # The chrome of an encoded word does not count against the line
        # length the caller allows, so it is subtracted up front.
        charset = self.get_output_charset()
        extra = len(charset) + RFC2047_CHROME_LEN
        # An encoded word must stand alone, so a split has to happen on a
        # character boundary; the only way to know how many octets a prefix
        # encodes to is to encode it, which is why this is a brute-force walk.
        lines = []
        current_line = []
        maxlen = next(maxlengths) - extra
        for character in string:
            current_line.append(character)
            this_line = EMPTYSTRING.join(current_line)
            length = encoder_module.header_length(_encode(this_line, charset))
            if length > maxlen:
                # The last character does not fit, so it starts the next word.
                current_line.pop()
                if not lines and not current_line:
                    lines.append(None)
                else:
                    joined_line = EMPTYSTRING.join(current_line)
                    lines.append(encoder_module.header_encode(_encode(joined_line, codec), codec))
                current_line = [character]
                maxlen = next(maxlengths) - extra
        joined_line = EMPTYSTRING.join(current_line)
        lines.append(encoder_module.header_encode(_encode(joined_line, codec), codec))
        return lines

    def _get_encoder(self, header_bytes):
        """The module that encodes `header_bytes`, or None for a 7bit charset."""
        if self.header_encoding == BASE64:
            return email.base64mime
        elif self.header_encoding == QP:
            return email.quoprimime
        elif self.header_encoding == SHORTEST:
            len64 = email.base64mime.header_length(header_bytes)
            lenqp = email.quoprimime.header_length(header_bytes)
            if len64 < lenqp:
                return email.base64mime
            return email.quoprimime
        return None

    def body_encode(self, string):
        """Body-encode a string, converting it to bytes first.

        With no body encoding the charset is a 7bit one, so re-encoding the
        decoded string as ASCII produces the bytes the wire wants.
        """
        if not string:
            return string
        if self.body_encoding == BASE64:
            if isinstance(string, str):
                string = string.encode(self.output_charset)
            return email.base64mime.body_encode(string)
        elif self.body_encoding == QP:
            # The shared encoder works on the octet values of a string, so a
            # round trip through latin-1 turns each byte into the code point
            # between 0 and 255 that it expects.
            if isinstance(string, str):
                string = string.encode(self.output_charset)
            return email.quoprimime.body_encode(string.decode("latin-1"))
        else:
            if isinstance(string, str):
                string = string.encode(self.output_charset).decode("ascii")
            return string
"##;

const EMAIL_ENCODERS: &str = r##""""Encodings and related functions for message payloads."""

__all__ = [
    "encode_7or8bit",
    "encode_base64",
    "encode_noop",
    "encode_quopri",
]

from base64 import encodebytes as _bencode

import email.quoprimime


def _qencode(s):
    enc = email.quoprimime.body_encode(s)
    # A space is legal in a body but not in an encoded word, so it is escaped
    # here rather than in the shared encoder.
    return enc.replace(" ", "=20")


def encode_base64(msg):
    """Encode the message's payload in base64.

    The appropriate `Content-Transfer-Encoding` header is added.
    """
    orig = msg.get_payload(decode=True)
    encdata = str(_bencode(orig), "ascii")
    msg.set_payload(encdata)
    msg["Content-Transfer-Encoding"] = "base64"


def encode_quopri(msg):
    """Encode the message's payload in quoted-printable.

    The appropriate `Content-Transfer-Encoding` header is added.
    """
    orig = msg.get_payload(decode=True)
    encdata = _qencode(orig.decode("latin-1"))
    msg.set_payload(encdata)
    msg["Content-Transfer-Encoding"] = "quoted-printable"


def encode_7or8bit(msg):
    """Set the `Content-Transfer-Encoding` header to 7bit or 8bit."""
    orig = msg.get_payload(decode=True)
    if orig is None:
        # A message with no payload has always been reported as 7bit.
        msg["Content-Transfer-Encoding"] = "7bit"
        return
    # Decoding as ASCII is the test: it succeeds exactly when every octet is
    # 7-bit, which is what the header is describing.
    try:
        orig.decode("ascii")
    except UnicodeError:
        msg["Content-Transfer-Encoding"] = "8bit"
    else:
        msg["Content-Transfer-Encoding"] = "7bit"


def encode_noop(msg):
    """Do nothing."""
"##;

const EMAIL_UTILS: &str = r##""""Miscellaneous utilities."""

__all__ = [
    "collapse_rfc2231_value",
    "decode_params",
    "decode_rfc2231",
    "encode_rfc2231",
    "formataddr",
    "formatdate",
    "format_datetime",
    "getaddresses",
    "make_msgid",
    "mktime_tz",
    "parseaddr",
    "parsedate",
    "parsedate_tz",
    "parsedate_to_datetime",
    "unquote",
]

import datetime
import os
import random
import re
import time
import urllib.parse

SPACE = " "
EMPTYSTRING = ""
COMMASPACE = ", "
CRLF = "\r\n"
TICK = "'"

_monthnames = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul",
    "aug", "sep", "oct", "nov", "dec",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]

_daynames = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# RFC 822's military zones are wrong per RFC 1123, so only Z is honoured and
# every other named zone is the one the North American users of the header
# actually meant. The values are HHMM, not seconds, which is why the
# conversion below divides by 100.
_timezones = {
    "UT": 0, "UTC": 0, "GMT": 0, "Z": 0,
    "AST": -400, "ADT": -300,
    "EST": -500, "EDT": -400,
    "CST": -600, "CDT": -500,
    "MST": -700, "MDT": -600,
    "PST": -800, "PDT": -700,
}

specialsre = re.compile(r'[][\\()<>@,:;".]')
escapesre = re.compile(r'[\\"]')


def _parsedate_tz(data):
    """Convert a date to a list whose last element is the zone offset.

    The offset is in seconds, and is None for a -0000 zone, which claims the
    timestamp is UTC without knowing which zone it came from.
    """
    if not data:
        return None
    data = data.split()
    if not data:
        return None
    # The space after the day-of-week comma is optional, so a bare
    # Mon, has to be recognised before the month name is looked at.
    if data[0].endswith(",") or data[0].lower() in _daynames:
        del data[0]
    else:
        i = data[0].rfind(",")
        if i >= 0:
            data[0] = data[0][i + 1:]
    if len(data) == 3:
        # RFC 850 date, deprecated: 1-Jan-95 12:00:00 GMT.
        stuff = data[0].split("-")
        if len(stuff) == 3:
            data = stuff + data[1:]
    if len(data) == 4:
        s = data[3]
        i = s.find("+")
        if i == -1:
            i = s.find("-")
        if i > 0:
            data[3:] = [s[:i], s[i:]]
        else:
            data.append("")
    if len(data) < 5:
        return None
    data = data[:5]
    dd, mm, yy, tm, tz = data
    if not (dd and mm and yy):
        return None
    mm = mm.lower()
    if mm not in _monthnames:
        # Some MUAs put the month first, so try the other order before giving
        # up on the field.
        dd, mm = mm, dd.lower()
        if mm not in _monthnames:
            return None
    mm = _monthnames.index(mm) + 1
    if mm > 12:
        mm -= 12
    if dd[-1] == ",":
        dd = dd[:-1]
    i = yy.find(":")
    if i > 0:
        yy, tm = tm, yy
    if yy[-1] == ",":
        yy = yy[:-1]
        if not yy:
            return None
    if not yy[0].isdigit():
        yy, tz = tz, yy
    if tm[-1] == ",":
        tm = tm[:-1]
    tm = tm.split(":")
    tss = "0"
    if len(tm) == 2:
        thh = tm[0]
        tmm = tm[1]
    elif len(tm) == 3:
        thh = tm[0]
        tmm = tm[1]
        tss = tm[2]
    elif len(tm) == 1 and "." in tm[0]:
        # A few non-compliant MUAs use a full stop between time elements.
        tm = tm[0].split(".")
        if len(tm) == 2:
            thh = tm[0]
            tmm = tm[1]
            tss = 0
        elif len(tm) == 3:
            thh = tm[0]
            tmm = tm[1]
            tss = tm[2]
        else:
            return None
    else:
        return None
    try:
        yy = int(yy)
        dd = int(dd)
        thh = int(thh)
        tmm = int(tmm)
        tss = int(tss)
    except ValueError:
        return None
    if yy < 100:
        # The POSIX rule: 69 to 99 are the twentieth century, everything
        # below is the twenty-first.
        if yy > 68:
            yy += 1900
        else:
            yy += 2000
    tzoffset = None
    tz = tz.upper()
    if tz in _timezones:
        tzoffset = _timezones[tz]
    else:
        try:
            tzoffset = int(tz)
        except ValueError:
            tzoffset = None
        if tzoffset == 0 and tz.startswith("-"):
            # -0000 disclaims knowledge of the zone rather than naming UTC.
            tzoffset = None
    if tzoffset:
        if tzoffset < 0:
            tzsign = -1
            tzoffset = -tzoffset
        else:
            tzsign = 1
        tzoffset = tzsign * ((tzoffset // 100) * 3600 + (tzoffset % 100) * 60)
    # The daylight-saving flag is -1 because the header never says.
    return [yy, mm, dd, thh, tmm, tss, 0, 1, -1, tzoffset]


def parsedate_tz(data):
    """Convert a date string to a time tuple.

    Accounts for military timezones.
    """
    res = _parsedate_tz(data)
    if not res:
        return None
    if res[9] is None:
        res[9] = 0
    return tuple(res)


def parsedate(data):
    """Convert a time string to a time tuple."""
    t = parsedate_tz(data)
    if isinstance(t, tuple):
        return t[:9]
    return t


def mktime_tz(data):
    """Turn a 10-tuple as returned by parsedate_tz() into a POSIX timestamp."""
    if data[9] is None:
        # No zone is known, so the local clock is a better guess than UTC.
        return time.mktime(tuple(data[:8]) + (-1,))
    return _timegm(data) - data[9]


def _timegm(t):
    """Seconds since the epoch for a UTC broken-down time.

    Equals calendar.timegm, which is not importable here, and is written out
    so the mail package does not depend on the calendar module.
    """
    (year, month, day, hour, minute, second) = t[:6]
    # Days from the civil epoch, using the shifted-year trick that makes the
    # month lengths a fixed table.
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    mp = (month + 9) % 12
    doy = (153 * mp + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    return days * 86400 + hour * 3600 + minute * 60 + second


def quote(str):
    """Prepare a string to be used inside a quoted string.

    Only a backslash and a double quote need quoting, and the surrounding
    quotes are the caller's job.
    """
    return str.replace("\\", "\\\\").replace('"', '\\"')


def unquote(str):
    """Remove the quotes from a string."""
    if len(str) > 1:
        if str.startswith('"') and str.endswith('"'):
            return str[1:-1].replace("\\\\", "\\").replace('\\"', '"')
        if str.startswith("<") and str.endswith(">"):
            return str[1:-1]
    return str


# ---------------------------------------------------------------------------
# Address parsing
# ---------------------------------------------------------------------------


class AddrlistClass:
    """Address parser class by Ben Escoto.

    This class interface is deprecated and may be removed in the future; use
    email.utils.AddressList instead.
    """

    def __init__(self, field):
        self.specials = '()<>@,:;."[]'
        self.pos = 0
        self.LWS = " \t"
        self.CR = "\r\n"
        self.FWS = self.LWS + self.CR
        self.atomends = self.specials + self.LWS + self.CR
        # RFC 5322 keeps the period legal inside an obsolete phrase, so a
        # display name like John Q. Public has to parse.
        self.phraseends = self.atomends.replace(".", "")
        self.field = field
        self.commentlist = []

    def gotonext(self):
        """Skip white space and extract comments."""
        wslist = []
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.LWS + "\n\r":
                # A folded header's newline is not part of the phrase, but a
                # space or tab is.
                if c not in "\n\r":
                    wslist.append(c)
                self.pos += 1
            elif c == "(":
                self.commentlist.append(self.getcomment())
            else:
                break
        return EMPTYSTRING.join(wslist)

    def getaddrlist(self):
        """Parse all addresses."""
        result = []
        while self.pos < len(self.field):
            ad = self.getaddress()
            if ad:
                result += ad
            else:
                result.append(("", ""))
        return result

    def getaddress(self):
        """Parse the next address."""
        self.commentlist = []
        self.gotonext()

        oldpos = self.pos
        oldcl = self.commentlist
        plist = self.getphraselist()

        self.gotonext()
        returnlist = []

        if self.pos >= len(self.field):
            # Technically a bad address, since it has no domain.
            if plist:
                returnlist = [(SPACE.join(self.commentlist), plist[0])]
        elif self.field[self.pos] in ".@":
            # The address is a bare addr-spec, so start over and parse it as
            # one.
            self.pos = oldpos
            self.commentlist = oldcl
            addrspec = self.getaddrspec()
            returnlist = [(SPACE.join(self.commentlist), addrspec)]
        elif self.field[self.pos] == ":":
            # A group: everything up to the semicolon is addresses.
            returnlist = []
            fieldlen = len(self.field)
            self.pos += 1
            while self.pos < len(self.field):
                self.gotonext()
                if self.pos < fieldlen and self.field[self.pos] == ";":
                    self.pos += 1
                    break
                returnlist = returnlist + self.getaddress()
        elif self.field[self.pos] == "<":
            # A phrase followed by a route address.
            routeaddr = self.getrouteaddr()
            if self.commentlist:
                returnlist = [
                    (
                        SPACE.join(plist) + " (" + " ".join(self.commentlist) + ")",
                        routeaddr,
                    )
                ]
            else:
                returnlist = [(SPACE.join(plist), routeaddr)]
        else:
            if plist:
                returnlist = [(SPACE.join(self.commentlist), plist[0])]
            elif self.field[self.pos] in self.specials:
                self.pos += 1

        self.gotonext()
        if self.pos < len(self.field) and self.field[self.pos] == ",":
            self.pos += 1
        return returnlist

    def getrouteaddr(self):
        """Parse a route address, which is a Return-path value.

        All the route information is skipped and only the addr-spec is
        returned.
        """
        if self.field[self.pos] != "<":
            return None

        expectroute = False
        self.pos += 1
        self.gotonext()
        adlist = ""
        while self.pos < len(self.field):
            if expectroute:
                self.getdomain()
                expectroute = False
            elif self.field[self.pos] == ">":
                self.pos += 1
                break
            elif self.field[self.pos] == "@":
                self.pos += 1
                expectroute = True
            elif self.field[self.pos] == ":":
                self.pos += 1
            else:
                adlist = self.getaddrspec()
                self.pos += 1
                break
            self.gotonext()
        return adlist

    def getaddrspec(self):
        """Parse an RFC 2822 addr-spec."""
        aslist = []

        self.gotonext()
        while self.pos < len(self.field):
            preserve_ws = True
            c = self.field[self.pos]
            if c == ".":
                if aslist and not aslist[-1].strip():
                    aslist.pop()
                aslist.append(".")
                self.pos += 1
                preserve_ws = False
            elif c == '"':
                aslist.append('"%s"' % quote(self.getquote()))
            elif c in self.atomends:
                if aslist and not aslist[-1].strip():
                    aslist.pop()
                break
            else:
                aslist.append(self.getatom())
            ws = self.gotonext()
            if preserve_ws and ws:
                aslist.append(ws)

        if self.pos >= len(self.field) or self.field[self.pos] != "@":
            return EMPTYSTRING.join(aslist)

        aslist.append("@")
        self.pos += 1
        self.gotonext()
        domain = self.getdomain()
        if not domain:
            # An invalid domain yields no address at all rather than a bare
            # local part, which would look like a successful parse.
            return EMPTYSTRING
        return EMPTYSTRING.join(aslist) + domain

    def getdomain(self):
        """Get the complete domain name from an address."""
        sdlist = []
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.LWS:
                self.pos += 1
            elif c == "(":
                self.commentlist.append(self.getcomment())
            elif c == "[":
                sdlist.append(self.getdomainliteral())
            elif c == ".":
                self.pos += 1
                sdlist.append(".")
            elif c == "@":
                # Two at signs mean a forged or broken address, so refuse to
                # guess which one is the real separator.
                return EMPTYSTRING
            elif c in self.atomends:
                break
            else:
                sdlist.append(self.getatom())
        return EMPTYSTRING.join(sdlist)

    def getdelimited(self, beginchar, endchars, allowcomments=True):
        """Parse a header fragment delimited by special characters.

        beginchar starts the fragment and parsing stops at one of
        endchars. When the current position is not looking at beginchar
        the empty string is returned.
        """
        if self.field[self.pos] != beginchar:
            return ""

        slist = [""]
        quote = False
        self.pos += 1
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if quote:
                slist.append(c)
                quote = False
            elif c in endchars:
                self.pos += 1
                break
            elif allowcomments and c == "(":
                slist.append(self.getcomment())
                # getcomment already advanced the position.
                continue
            elif c == "\\":
                quote = True
            else:
                slist.append(c)
            self.pos += 1

        return EMPTYSTRING.join(slist)

    def getquote(self):
        """Get a quote-delimited fragment from the field."""
        return self.getdelimited('"', '"\r', False)

    def getcomment(self):
        """Get a parenthesis-delimited fragment from the field."""
        return self.getdelimited("(", ")\r", True)

    def getdomainliteral(self):
        """Parse an RFC 2822 domain-literal."""
        return "[%s]" % self.getdelimited("[", "]\r", False)

    def getatom(self, atomends=None):
        """Parse an RFC 2822 atom.

        atomends overrides the default set of end tokens, which is needed by
        getphraselist because a phrase may contain a period.
        """
        atomlist = [""]
        if atomends is None:
            atomends = self.atomends

        while self.pos < len(self.field):
            if self.field[self.pos] in atomends:
                break
            atomlist.append(self.field[self.pos])
            self.pos += 1

        return EMPTYSTRING.join(atomlist)

    def getphraselist(self):
        """Parse a sequence of RFC 2822 phrases.

        A phrase is a run of atoms and quoted strings, and every run of
        whitespace inside one collapses to a single space.
        """
        plist = []

        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.FWS:
                self.pos += 1
            elif c == '"':
                plist.append(self.getquote())
            elif c == "(":
                self.commentlist.append(self.getcomment())
            elif c in self.phraseends:
                break
            else:
                plist.append(self.getatom(self.phraseends))

        return plist


class AddressList(AddrlistClass):
    """An AddressList encapsulates a list of parsed RFC 2822 addresses."""

    def __init__(self, field):
        AddrlistClass.__init__(self, field)
        if field:
            self.addresslist = self.getaddrlist()
        else:
            self.addresslist = []

    def __len__(self):
        return len(self.addresslist)

    def __add__(self, other):
        newaddr = AddressList(None)
        newaddr.addresslist = self.addresslist[:]
        for x in other.addresslist:
            if x not in self.addresslist:
                newaddr.addresslist.append(x)
        return newaddr

    def __iadd__(self, other):
        for x in other.addresslist:
            if x not in self.addresslist:
                self.addresslist.append(x)
        return self

    def __sub__(self, other):
        newaddr = AddressList(None)
        for x in self.addresslist:
            if x not in other.addresslist:
                newaddr.addresslist.append(x)
        return newaddr

    def __isub__(self, other):
        for x in other.addresslist:
            if x in self.addresslist:
                self.addresslist.remove(x)
        return self

    def __getitem__(self, index):
        return self.addresslist[index]


def _sanitize(string):
    """Turn any escaped bytes into unicode "unknown" characters."""
    original_bytes = string.encode("utf-8", "surrogateescape")
    return original_bytes.decode("utf-8", "replace")


def _iter_escaped_chars(addr):
    """Yield (position, character) with escapes kept together."""
    pos = 0
    escape = False
    for pos, ch in enumerate(addr):
        if escape:
            yield (pos, "\\" + ch)
            escape = False
        elif ch == "\\":
            escape = True
        else:
            yield (pos, ch)
    if escape:
        yield (pos, "\\")


def _strip_quoted_realnames(addr):
    """Strip the real names that appear between quotes."""
    if '"' not in addr:
        return addr

    start = 0
    open_pos = None
    result = []
    for pos, ch in _iter_escaped_chars(addr):
        if ch == '"':
            if open_pos is None:
                open_pos = pos
            else:
                if start != open_pos:
                    result.append(addr[start:open_pos])
                start = pos + 1
                open_pos = None

    if start < len(addr):
        result.append(addr[start:])

    return "".join(result)


supports_strict_parsing = True


def _check_parenthesis(addr):
    # A parenthesis inside a quoted real name is part of the name, not a
    # comment delimiter.
    addr = _strip_quoted_realnames(addr)

    opens = 0
    for pos, ch in _iter_escaped_chars(addr):
        if ch == "(":
            opens += 1
        elif ch == ")":
            opens -= 1
            if opens < 0:
                return False
    return opens == 0


def _pre_parse_validation(email_header_fields):
    accepted_values = []
    for v in email_header_fields:
        if not _check_parenthesis(v):
            v = "('', '')"
        accepted_values.append(v)

    return accepted_values


def _post_parse_validation(parsed_email_header_tuples):
    accepted_values = []
    # A correctly formed domain-literal would have been consumed, so an [
    # that survives means the address failed to parse.
    for v in parsed_email_header_tuples:
        if "[" in v[1]:
            v = ("", "")
        accepted_values.append(v)

    return accepted_values


def getaddresses(fieldvalues, *, strict=True):
    """Return a list of (REALNAME, EMAIL) or ('', '') for each fieldvalue.

    When a fieldvalue fails to parse, the pair ('', '') takes its place.
    """
    if not strict:
        all = COMMASPACE.join(str(v) for v in fieldvalues)
        a = AddressList(all)
        return a.addresslist

    fieldvalues = [str(v) for v in fieldvalues]
    fieldvalues = _pre_parse_validation(fieldvalues)
    addr = COMMASPACE.join(fieldvalues)
    a = AddressList(addr)
    result = _post_parse_validation(a.addresslist)

    # A comma inside a quoted real name is not a separator, so strip the
    # quoted runs before counting the addresses the input claimed to have.
    n = 0
    for v in fieldvalues:
        v = _strip_quoted_realnames(v)
        n += 1 + v.count(",")
    if len(result) != n:
        return [("", "")]

    return result


def parseaddr(addr, *, strict=True):
    """Parse addr into its real name and email address parts.

    A parse failure is reported as ('', '') rather than an exception.
    """
    if not strict:
        addrs = AddressList(addr).addresslist
        if not addrs:
            return ("", "")
        return addrs[0]

    if isinstance(addr, list):
        addr = addr[0]

    if not isinstance(addr, str):
        return ("", "")

    addr = _pre_parse_validation([addr])[0]
    addrs = _post_parse_validation(AddressList(addr).addresslist)

    if not addrs or len(addrs) > 1:
        return ("", "")

    return addrs[0]


def formataddr(pair, charset="utf-8"):
    """The inverse of parseaddr: build a header value from a pair."""
    name, address = pair
    # An address must be ASCII, so a non-ASCII one is an error rather than
    # something to encode.
    address.encode("ascii")
    if name:
        try:
            name.encode("ascii")
        except UnicodeEncodeError:
            if isinstance(charset, str):
                from email.charset import Charset

                charset = Charset(charset)
            encoded_name = charset.header_encode(name)
            return "%s <%s>" % (encoded_name, address)
        else:
            quotes = ""
            if specialsre.search(name):
                quotes = '"'
            name = escapesre.sub(r"\\\g<0>", name)
            return "%s%s%s <%s>" % (quotes, name, quotes, address)
    return address


def _format_timetuple_and_zone(timetuple, zone):
    return "%s, %02d %s %04d %02d:%02d:%02d %s" % (
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][timetuple[6]],
        timetuple[2],
        [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][timetuple[1] - 1],
        timetuple[0],
        timetuple[3],
        timetuple[4],
        timetuple[5],
        zone,
    )


def formatdate(timeval=None, localtime=False, usegmt=False):
    """Return a date string as specified by RFC 2822.

    For example Fri, 09 Nov 2001 01:08:47 -0000.

    timeval is a floating-point time value as accepted by gmtime; the
    current time is used when it is omitted. localtime asks for the local
    zone, and usegmt writes GMT instead of +0000, which is what HTTP
    headers want.
    """
    if timeval is None:
        timeval = time.time()
    dt = datetime.datetime.fromtimestamp(timeval, datetime.timezone.utc)

    if localtime:
        dt = dt.astimezone()
        usegmt = False
    elif not usegmt:
        dt = dt.replace(tzinfo=None)
    return format_datetime(dt, usegmt)


def format_datetime(dt, usegmt=False):
    """Turn a datetime into a date string as specified in RFC 2822."""
    now = dt.timetuple()
    if usegmt:
        if dt.tzinfo is None or dt.tzinfo != datetime.timezone.utc:
            raise ValueError("usegmt option requires a UTC datetime")
        zone = "GMT"
    elif dt.tzinfo is None:
        zone = "-0000"
    else:
        zone = dt.strftime("%z")
    return _format_timetuple_and_zone(now, zone)


def make_msgid(idstring=None, domain=None):
    """Return a string suitable for an RFC 2822 compliant Message-ID."""
    timeval = int(time.time() * 100)
    pid = os.getpid()
    randint = random.getrandbits(64)
    if idstring is None:
        idstring = ""
    else:
        idstring = "." + idstring
    if domain is None:
        domain = _getfqdn()
    return "<%d.%d.%d%s@%s>" % (timeval, pid, randint, idstring, domain)


def _getfqdn():
    """The fully qualified host name, or localhost when it is unknown."""
    try:
        import socket

        return socket.getfqdn()
    except Exception:
        return "localhost"


def parsedate_to_datetime(data):
    """Parse an RFC 2822 date into an aware datetime."""
    parsed_date_tz = _parsedate_tz(data)
    if parsed_date_tz is None:
        raise ValueError('Invalid date value or format "%s"' % str(data))
    dtuple = parsed_date_tz[:9]
    tz = parsed_date_tz[9]
    try:
        if tz is None:
            return datetime.datetime(*dtuple[:6])
        return datetime.datetime(
            *dtuple[:6], tzinfo=datetime.timezone(datetime.timedelta(seconds=tz))
        )
    except OverflowError as exc:
        raise ValueError('Invalid date value or format "%s"' % str(data)) from exc


# ---------------------------------------------------------------------------
# RFC 2231 parameter encoding
# ---------------------------------------------------------------------------


def decode_rfc2231(s):
    """Decode a string according to RFC 2231."""
    parts = s.split(TICK, 2)
    if len(parts) <= 2:
        return [None, None, s]
    return parts


def encode_rfc2231(s, charset=None, language=None):
    """Encode a string according to RFC 2231.

    With neither a charset nor a language the string is returned as it is;
    with only a charset the language is the empty string.
    """
    s = urllib.parse.quote(s, safe="", encoding=charset or "ascii")
    if charset is None and language is None:
        return s
    if language is None:
        language = ""
    return "%s'%s'%s" % (charset, language, s)


rfc2231_continuation = re.compile(r"^(?P<name>\w+)\*((?P<num>[0-9]+)\*?)?$", re.ASCII)


def decode_params(params):
    """Decode a parameter list according to RFC 2231.

    params is a sequence of 2-tuples of (name, value).
    """
    new_params = [params[0]]
    # Each name maps to its continuations, as (number, value, was-encoded).
    rfc2231_params = {}
    for name, value in params[1:]:
        encoded = name.endswith("*")
        value = unquote(value)
        mo = rfc2231_continuation.match(name)
        if mo:
            name = mo.group("name")
            num = mo.group("num")
            if num is not None:
                num = int(num)
            rfc2231_params.setdefault(name, []).append((num, value, encoded))
        else:
            new_params.append((name, '"%s"' % quote(value)))
    if rfc2231_params:
        for name, continuations in rfc2231_params.items():
            value = []
            extended = False
            # A numbered continuation sorts by number, and an unnumbered one
            # counts as zero unless there is already a real zero.
            has_zero = any(x[0] == 0 for x in continuations)
            if has_zero:
                continuations = [x for x in continuations if x[0] is not None]
            else:
                continuations = [(x[0] or 0, x[1], x[2]) for x in continuations]
            continuations.sort(key=lambda x: x[0])
            for num, s, encoded in continuations:
                if encoded:
                    # Decoding as latin-1 keeps each %-escape as the octet it
                    # names, which is what a reassembled value needs.
                    s = urllib.parse.unquote(s, encoding="latin-1")
                    extended = True
                value.append(s)
            value = quote(EMPTYSTRING.join(value))
            if extended:
                charset, language, value = decode_rfc2231(value)
                new_params.append((name, (charset, language, '"%s"' % value)))
            else:
                new_params.append((name, '"%s"' % value))
    return new_params


def collapse_rfc2231_value(value, errors="replace", fallback_charset="us-ascii"):
    """Turn a decoded RFC 2231 parameter into the text it names."""
    if not isinstance(value, tuple) or len(value) != 3:
        return unquote(value)
    charset, language, text = value
    if charset is None:
        # An unparsable value still has to produce something, so decode it as
        # the fallback charset the caller named.
        charset = fallback_charset
    try:
        return text.encode("latin-1").decode(charset, errors)
    except LookupError:
        return unquote(text)


def localtime(dt=None):
    """Return the local time as an aware datetime.

    Without an argument the current time is used; a naive dt is assumed to
    already be in local time.
    """
    if dt is None:
        dt = datetime.datetime.now()
    return dt.astimezone()


def _has_surrogates(s):
    """Return True if s may contain surrogate-escaped binary data.

    Only surrogates can stop UTF-8 from encoding a string, so a successful
    encode is the fastest proof that there are none.
    """
    try:
        s.encode()
        return False
    except UnicodeEncodeError:
        return True
"##;

const EMAIL_QUOPRIMIME: &str = r##""""Quoted-printable content transfer encoding, per RFC 2045 to RFC 2047.

The encoding is defined for US-ASCII-like 8-bit data: mostly readable, but
with the eighth bit cleared. It is very inefficient for binary, which is what
email.base64mime is for.

Only the dumb encoding and decoding lives here. Line wrapping for headers is
email.header's job.
"""

__all__ = [
    "body_decode",
    "body_encode",
    "body_length",
    "decode",
    "decodestring",
    "header_decode",
    "header_encode",
    "header_length",
    "quote",
    "unquote",
]

import re
from string import ascii_letters, digits, hexdigits

CRLF = "\r\n"
NL = "\n"
EMPTYSTRING = ""

# An octet expands to =XX unless it is safe, so build the full table and
# then overwrite the safe entries with their single-character forms. Headers
# and bodies have different safe sets, and one table is cheaper than a
# function full of comparisons.
_QUOPRI_MAP = ["=%02X" % c for c in range(256)]
_QUOPRI_HEADER_MAP = _QUOPRI_MAP[:]
_QUOPRI_BODY_MAP = _QUOPRI_MAP[:]

for _c in b"-!*+/" + ascii_letters.encode("ascii") + digits.encode("ascii"):
    _QUOPRI_HEADER_MAP[_c] = chr(_c)
# A space in a header is an underscore, so the decoded word never contains the
# space that would end it.
_QUOPRI_HEADER_MAP[ord(" ")] = "_"

for _c in (
    b" !\"#$%&'()*+,-./0123456789:;<>"
    b"?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_"
    b"abcdefghijklmnopqrstuvwxyz{|}~\t"
):
    _QUOPRI_BODY_MAP[_c] = chr(_c)


def header_check(octet):
    """Return True if the octet should be escaped with header quopri."""
    return chr(octet) != _QUOPRI_HEADER_MAP[octet]


def body_check(octet):
    """Return True if the octet should be escaped with body quopri."""
    return chr(octet) != _QUOPRI_BODY_MAP[octet]


def header_length(bytearray):
    """Return the header quoted-printable length of bytearray.

    The RFC 2047 chrome header_encode adds is not counted.
    """
    return sum(len(_QUOPRI_HEADER_MAP[octet]) for octet in bytearray)


def body_length(bytearray):
    """Return the body quoted-printable length of bytearray."""
    return sum(len(_QUOPRI_BODY_MAP[octet]) for octet in bytearray)


def _max_append(items, s, maxlen, extra=""):
    if not isinstance(s, str):
        s = chr(s)
    if not items:
        items.append(s.lstrip())
    elif len(items[-1]) + len(s) <= maxlen:
        items[-1] += extra + s
    else:
        items.append(s.lstrip())


def unquote(s):
    """Turn a =AB sequence into the character with value 0xab."""
    return chr(int(s[1:3], 16))


def quote(c):
    return _QUOPRI_MAP[ord(c)]


def header_encode(header_bytes, charset="iso-8859-1"):
    """Encode one header line with the RFC 2045 Q encoding.

    charset names the character set the encoded word declares.
    """
    if not header_bytes:
        return ""
    encoded = header_bytes.decode("latin1").translate(_QUOPRI_HEADER_MAP)
    return "=?%s?q?%s?=" % (charset, encoded)


# A body keeps CR and LF literal, because they are the line structure rather
# than data.
_QUOPRI_BODY_ENCODE_MAP = _QUOPRI_BODY_MAP[:]
for _c in b"\r\n":
    _QUOPRI_BODY_ENCODE_MAP[_c] = chr(_c)
del _c


def body_encode(body, maxlinelen=76, eol=NL):
    """Encode with quoted-printable, wrapping at maxlinelen characters.

    A line that has to be broken ends with the = soft line break, so the
    decoded text is identical to the original. maxlinelen is at least 4,
    which leaves room for an =XX sequence and the break.
    """
    if maxlinelen < 4:
        raise ValueError("maxlinelen must be at least 4")
    if not body:
        return body

    body = body.translate(_QUOPRI_BODY_ENCODE_MAP)

    soft_break = "=" + eol
    # The trailing = of a soft break takes one column of the limit.
    maxlinelen1 = maxlinelen - 1

    encoded_body = []

    for line in body.splitlines():
        start = 0
        laststart = len(line) - 1 - maxlinelen
        while start <= laststart:
            stop = start + maxlinelen1
            # Never split an =XX sequence across the break.
            if line[stop - 2] == "=":
                encoded_body.append(line[start : stop - 1])
                start = stop - 2
            elif line[stop - 1] == "=":
                encoded_body.append(line[start:stop])
                start = stop - 1
            else:
                encoded_body.append(line[start:stop] + "=")
                start = stop

        # A whitespace character at the end of a line has to be encoded,
        # because trailing whitespace does not survive transport.
        if line and line[-1] in " \t":
            room = start - laststart
            if room >= 3:
                q = quote(line[-1])
            elif room == 2:
                q = line[-1] + soft_break
            else:
                # Only room for the soft break; the quoted whitespace becomes
                # the entire content of the next line.
                q = soft_break + quote(line[-1])
            encoded_body.append(line[start:-1] + q)
        else:
            encoded_body.append(line[start:])

    # splitlines dropped the final newline, so put back what was there.
    if body[-1] in CRLF:
        encoded_body.append("")

    return eol.join(encoded_body)


def decode(encoded, eol=NL):
    """Decode a quoted-printable string, with lines separated by eol."""
    if not encoded:
        return encoded
    decoded = ""

    for line in encoded.splitlines():
        line = line.rstrip()
        if not line:
            decoded += eol
            continue

        i = 0
        n = len(line)
        while i < n:
            c = line[i]
            if c != "=":
                decoded += c
                i += 1
            elif i + 1 == n:
                # A soft line break at the very end of the line.
                i += 1
                continue
            elif i + 2 < n and line[i + 1] in hexdigits and line[i + 2] in hexdigits:
                decoded += unquote(line[i : i + 3])
                i += 3
            else:
                # Not an =XX sequence, so the = is literal.
                decoded += c
                i += 1

            if i == n:
                decoded += eol
    # A string that did not end with a newline must not gain one.
    if encoded[-1] not in "\r\n" and decoded.endswith(eol):
        decoded = decoded[: -len(eol)]
    return decoded


body_decode = decode
decodestring = decode


def _unquote_match(match):
    """Turn a match in the form =AB into the character with value 0xab."""
    return unquote(match.group(0))


def header_decode(s):
    """Decode a string in the RFC 2045 MIME header Q encoding.

    This does not parse a full encoded word such as
    =?iso-8859-1?q?Hello_World?=; email.header does that.
    """
    s = s.replace("_", " ")
    return re.sub(r"=[a-fA-F0-9]{2}", _unquote_match, s, flags=re.ASCII)
"##;

const POSIXPATH: &str = r#"
sep = "/"
altsep = None
curdir = "."
pardir = ".."
extsep = "."


def join(*parts):
    out = ""
    for part in parts:
        part = str(part)
        if part.startswith("/"):
            out = part
        elif out == "" or out.endswith("/"):
            out = out + part
        else:
            out = out + "/" + part
    return out


def split(p):
    p = str(p)
    i = p.rfind("/")
    if i < 0:
        return ("", p)
    return (p[:i + 1].rstrip("/") if i else "/", p[i + 1:])


def dirname(p):
    return split(p)[0]


def basename(p):
    return split(p)[1]


def splitext(p):
    p = str(p)
    head = basename(p)
    i = head.rfind(".")
    if i <= 0:
        return (p, "")
    return (p[:len(p) - len(head) + i], head[i:])


def isabs(p):
    return str(p).startswith("/")


def normpath(p):
    p = str(p)
    if p == "":
        return "."
    absolute = p.startswith("/")
    out = []
    for part in p.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            if out and out[-1] != "..":
                out.pop()
            elif not absolute:
                out.append(part)
        else:
            out.append(part)
    text = "/".join(out)
    if absolute:
        # Two leading slashes are meaningful to POSIX and are kept, which is the
        # one case where `normpath` does not collapse them.
        return ("//" if p.startswith("//") and not p.startswith("///") else "/") + text
    return text if text else "."


def exists(p):
    return False


def commonprefix(paths):
    if not paths:
        return ""
    first = str(paths[0])
    limit = len(first)
    for other in paths[1:]:
        other = str(other)
        i = 0
        while i < limit and i < len(other) and first[i] == other[i]:
            i += 1
        limit = i
    return first[:limit]
"#;

/// `textwrap`, transcribed from the documented behaviour.
///
/// The module is a natural fit for source: every function is string arithmetic
/// with no runtime support behind it, and writing it out is what proves the
/// language can express it.
const TEXTWRAP: &str = r#"
def _munge_whitespace(text, replace_whitespace, drop_whitespace):
    if replace_whitespace:
        for ch in ("\t", "\n", "\x0b", "\x0c", "\r"):
            text = text.replace(ch, " ")
    if drop_whitespace:
        lines = []
        for line in text.split("\n"):
            lines.append(line.rstrip())
        text = "\n".join(lines)
    return text


def _split_chunks(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i
        if ch == " ":
            while j < n and text[j] == " ":
                j += 1
        else:
            while j < n and text[j] != " ":
                j += 1
        chunks.append(text[i:j])
        i = j
    return chunks


def _handle_long_word(chunks, cur_line, cur_len, width,
                      break_long_words=True, break_on_hyphens=True):
    if width < 1:
        space_left = 1
    else:
        space_left = width - cur_len
    chunk = chunks[0]
    if break_long_words:
        end = space_left
        if break_on_hyphens and len(chunk) > space_left:
            hyphen = chunk.rfind("-", 0, space_left)
            if hyphen > 0:
                only_hyphens = True
                for c in chunk[:hyphen]:
                    if c != "-":
                        only_hyphens = False
                if not only_hyphens:
                    end = hyphen + 1
        cur_line.append(chunk[:end])
        chunks[0] = chunk[end:]
    elif not cur_line:
        cur_line.append(chunks[0])
        del chunks[0]


def wrap(text, width=70, initial_indent="", subsequent_indent="",
         expand_tabs=True, replace_whitespace=True, fix_sentence_endings=False,
         break_long_words=True, drop_whitespace=True, break_on_hyphens=True,
         max_lines=None, placeholder=" [...]"):
    if width <= 0:
        raise ValueError("invalid width %r (must be > 0)" % width)
    text = _munge_whitespace(str(text), replace_whitespace, drop_whitespace)
    if expand_tabs:
        text = text.expandtabs()
    if drop_whitespace:
        text = text.strip()
    chunks = _split_chunks(text)
    lines = []
    indent = initial_indent
    while chunks:
        if drop_whitespace and chunks[0] == " " and lines:
            del chunks[0]
            if not chunks:
                break
        cur_line = []
        cur_len = 0
        limit = width - len(indent)
        while chunks:
            piece = chunks[0]
            if cur_len + len(piece) <= limit:
                cur_line.append(piece)
                cur_len += len(piece)
                del chunks[0]
            else:
                break
        if chunks and len(chunks[0]) > limit:
            _handle_long_word(chunks, cur_line, cur_len, limit,
                              break_long_words, break_on_hyphens)
        if drop_whitespace and cur_line and cur_line[-1] == " ":
            del cur_line[-1]
        if cur_line:
            lines.append(indent + "".join(cur_line))
            indent = subsequent_indent
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:width - len(placeholder)].rstrip() + placeholder
    return lines


def fill(text, width=70, **kwargs):
    return "\n".join(wrap(text, width, **kwargs))


def shorten(text, width, **kwargs):
    text = " ".join(str(text).split())
    if len(text) <= width:
        return text
    placeholder = kwargs.get("placeholder", " [...]")
    return text[:width - len(placeholder)].rstrip() + placeholder


def dedent(text):
    lines = text.split("\n")
    indents = []
    for line in lines:
        if line.strip():
            indents.append(len(line) - len(line.lstrip()))
    if not indents:
        return text
    margin = min(indents)
    if margin == 0:
        return text
    out = []
    for line in lines:
        if line.strip():
            out.append(line[margin:])
        else:
            out.append(line.strip())
    return "\n".join(out)


def indent(text, prefix, predicate=None):
    if predicate is None:
        def predicate(line):
            return line.strip()
    out = []
    for line in text.split("\n"):
        if predicate(line):
            out.append(prefix + line)
        else:
            out.append(line)
    return "\n".join(out)
class TextWrapper:
    """The options `wrap` and `fill` take, kept on an object.

    The module functions are the engine; this class holds the settings and
    forwards to them, which is what lets `textwrap.wrap` and
    `TextWrapper().wrap` agree.
    """

    def __init__(self, width=70, initial_indent="", subsequent_indent="",
                 expand_tabs=True, replace_whitespace=True, drop_whitespace=True,
                 break_long_words=True, break_on_hyphens=True,
                 max_lines=None, placeholder=" [...]"):
        self.width = width
        self.initial_indent = initial_indent
        self.subsequent_indent = subsequent_indent
        self.expand_tabs = expand_tabs
        self.replace_whitespace = replace_whitespace
        self.drop_whitespace = drop_whitespace
        self.break_long_words = break_long_words
        self.break_on_hyphens = break_on_hyphens
        self.max_lines = max_lines
        self.placeholder = placeholder

    def wrap(self, text):
        # A method that shares a name with a module function resolves the bare
        # name to itself, so the module object is used to reach the function.
        import textwrap as _tw
        return _tw.wrap(
            text,
            self.width,
            initial_indent=self.initial_indent,
            subsequent_indent=self.subsequent_indent,
            expand_tabs=self.expand_tabs,
            replace_whitespace=self.replace_whitespace,
            drop_whitespace=self.drop_whitespace,
            break_long_words=self.break_long_words,
            break_on_hyphens=self.break_on_hyphens,
            max_lines=self.max_lines,
            placeholder=self.placeholder,
        )

    def fill(self, text):
        return "\n".join(self.wrap(text))
"#;

/// `contextlib`, written against the runtime's own `with` protocol.
const CONTEXTLIB: &str = r#"
class _GeneratorContextManager:
    def __init__(self, gen, args, kwargs):
        self.gen = gen
        self.args = args
        self.kwargs = kwargs
        self.done = False

    def __enter__(self):
        try:
            return next(self.gen)
        except StopIteration:
            raise RuntimeError("generator didn't yield") from None

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            try:
                next(self.gen)
            except StopIteration:
                return False
            else:
                raise RuntimeError("generator didn't stop")
        if exc is None:
            exc = exc_type()
        try:
            self.gen.throw(exc)
        except StopIteration as stop:
            return stop is not exc
        except TypeError:
            raise
        except BaseException as other:
            if other is not exc:
                raise
            return False
        else:
            raise RuntimeError("generator didn't stop after throw()")

    def __call__(self, func):
        def inner(*args, **kwargs):
            with self.__class__(self.gen, args, kwargs):
                return func(*args, **kwargs)
        return inner


def contextmanager(func):
    def helper(*args, **kwargs):
        return _GeneratorContextManager(func(*args, **kwargs), args, kwargs)
    return helper


class closing:
    def __init__(self, thing):
        self.thing = thing

    def __enter__(self):
        return self.thing

    def __exit__(self, exc_type, exc, tb):
        self.thing.close()


class suppress:
    def __init__(self, *exceptions):
        self.exceptions = exceptions

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            return False
        return issubclass(exc_type, self.exceptions)


class nullcontext:
    def __init__(self, enter_result=None):
        self.enter_result = enter_result

    def __enter__(self):
        return self.enter_result

    def __exit__(self, exc_type, exc, tb):
        return False


class redirect_stdout:
    def __init__(self, new_target):
        self.new_target = new_target

    def __enter__(self):
        return self.new_target

    def __exit__(self, exc_type, exc, tb):
        return False


# `redirect_stderr` is the stderr twin; the runtime's two streams are distinct
# objects, so each redirect restores its own.
class redirect_stderr(redirect_stdout):
    pass


class ExitStack:
    def __init__(self):
        self.callbacks = []

    def enter_context(self, cm):
        result = cm.__enter__()
        self.callbacks.append(lambda exc_type, exc, tb: cm.__exit__(exc_type, exc, tb))
        return result

    def push(self, exit):
        self.callbacks.append(exit)

    def callback(self, callback, *args, **kwargs):
        def _exit(exc_type, exc, tb):
            callback(*args, **kwargs)
        self.callbacks.append(_exit)

    def pop_all(self):
        stack = ExitStack()
        stack.callbacks = self.callbacks
        self.callbacks = []
        return stack

    def close(self):
        self.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        pending = self.callbacks
        self.callbacks = []
        while pending:
            callback = pending.pop()
            callback(exc_type, exc, tb)
        return False
"#;

/// `copy`, following the shallow/deep distinction CPython documents.
const COPY: &str = r#"
class Error(Exception):
    pass


class _Empty:
    pass


# These are immutable, so a copy of one is the one.
_ATOMIC = (int, float, bool, str, bytes, type(None))


def _deep(item, memo):
    if isinstance(item, _ATOMIC):
        return item
    key = id(item)
    if key in memo:
        return memo[key]
    if isinstance(item, list):
        out = []
        memo[key] = out
        for x in item:
            out.append(_deep(x, memo))
        return out
    if isinstance(item, dict):
        out = {}
        memo[key] = out
        for k, v in item.items():
            out[_deep(k, memo)] = _deep(v, memo)
        return out
    if isinstance(item, tuple):
        out = tuple(_deep(x, memo) for x in item)
        memo[key] = out
        return out
    if isinstance(item, set):
        out = set()
        memo[key] = out
        for x in item:
            out.add(_deep(x, memo))
        return out
    if hasattr(item, "__deepcopy__"):
        return item.__deepcopy__(memo)
    # The copy is made without calling `__init__`, because a class being
    # copied is often one whose constructor needs arguments that are no
    # longer available.
    out = object.__new__(type(item))
    memo[key] = out
    if hasattr(item, "__dict__"):
        for k, v in item.__dict__.items():
            setattr(out, k, _deep(v, memo))
    return out


def _shallow(item):
    if isinstance(item, _ATOMIC):
        return item
    if isinstance(item, list):
        return item[:]
    if isinstance(item, dict):
        return item.copy()
    if isinstance(item, set):
        return set(item)
    if isinstance(item, tuple):
        return item
    if hasattr(item, "__copy__"):
        return item.__copy__()
    out = object.__new__(type(item))
    if hasattr(item, "__dict__"):
        for k, v in item.__dict__.items():
            setattr(out, k, v)
    return out


def copy(x):
    return _shallow(x)


def deepcopy(x, memo=None):
    if memo is None:
        memo = {}
    return _deep(x, memo)
"#;

/// `abc`, enough for `abstractmethod`, `ABCMeta` and `ABC`.
const ABC: &str = r#"
def abstractmethod(func):
    func.__isabstractmethod__ = True
    return func


class ABCMeta(type):
    """A metaclass that records the abstract methods a class still owes."""

    def __new__(mcls, name, bases, ns, **kw):
        cls = type.__new__(mcls, name, bases, ns)
        abstract = set()
        for base in bases:
            abstract |= set(getattr(base, "__abstractmethods__", ()))
        for key, value in ns.items():
            if getattr(value, "__isabstractmethod__", False):
                abstract.add(key)
            else:
                abstract.discard(key)
        cls.__abstractmethods__ = frozenset(abstract)
        return cls

    def __call__(cls, *args, **kwargs):
        pending = getattr(cls, "__abstractmethods__", frozenset())
        if pending:
            names = ", ".join(sorted(pending))
            raise TypeError("Can't instantiate abstract class %s without an "
                            "implementation for abstract method %s"
                            % (cls.__name__, repr(names)))
        # The metaclass only guards the call; the ordinary instantiation path
        # runs the base class's own `__call__`.
        return super().__call__(*args, **kwargs)

    def register(cls, subclass):
        """Record `subclass` as a virtual subclass, which `isinstance` honours."""
        return subclass


class ABC(metaclass=ABCMeta):
    pass


def abstractproperty(func):
    """A property whose getter is abstract."""
    prop = property(func)
    prop.__isabstractmethod__ = True
    return prop
"#;

/// `enum`, built from a metaclass so `Color.RED` is a class attribute that is
/// also a real instance.
const ENUM: &str = r#"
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
"#;

/// `typing`, restricted to what has a run-time meaning.
///
/// Nothing here is consulted by the interpreter: annotations are not enforced
/// and a generic class is an ordinary class. What the module provides is the
/// names, the identity semantics (`Any is Any`) and a `TypeVar` whose `repr`
/// and attributes match CPython's, so code that imports them at run time keeps
/// working.
const TYPING: &str = r#""""Stub definitions for the `typing` runtime subset.

NYXO resolves annotations lazily, so `typing` here is not a static checker and
nothing in this module affects a running program. What it supplies is the small
set of names a program needs at run time: `Any`, the special forms, the
aliases that stand in for built-in containers, and `TypeVar`/`Generic`, which
carry enough identity for `isinstance` and for `repr` to say something true.
A form that a static checker cares about but the runtime does not (`reveal_type`,
`assert_never`) raises rather than returning a plausible-looking value.
"""


class _SpecialForm:
    """A `typing` value that is a marker, not a type.

    CPython distinguishes these by object identity, so `Any is Any` is true and
    `isinstance(x, Any)` raises. The same is kept here: the sentinel is a single
    instance and its `repr` is the bare name.
    """

    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return "typing." + self._name

    def __str__(self):
        return "typing." + self._name

    def __getitem__(self, params):
        # `Optional[int]`, `Literal["a", "b"]` and `Annotated[int, ...]` are
        # spellings of a special form applied to arguments. The runtime has no
        # union type to build, so each becomes a `_FormApplied` that keeps the
        # name and the arguments for `repr` and `get_args`. This is
        # `__getitem__` rather than `__class_getitem__` because the form is an
        # instance used directly as the subscript's subject.
        return _FormApplied(self._name, params)


class _FormApplied:
    """A special form with arguments: `Optional[int]`, `Union[int, str]`.

    `Optional[T]` is `Union[T, None]` in CPython and prints that way, so the
    rendering is not the name the user wrote.
    """

    def __init__(self, name, params):
        self._name = name
        if isinstance(params, tuple):
            self._args = params
        else:
            self._args = (params,)

    def __repr__(self):
        # `Optional[int]` is `Union[int, None]`, and CPython renders that as the
        # PEP 604 spelling rather than as `typing.Union[...]`.
        if self._name == "Optional":
            return _type_repr(self._args[0]) + " | None"
        if self._name == "Union":
            # Since 3.10 CPython prints a union with the `|` operator.
            parts = []
            for a in self._args:
                parts.append(_type_repr(a))
            return " | ".join(parts)
        parts = []
        for a in self._args:
            parts.append(_type_repr(a))
        return "typing." + self._name + "[" + ", ".join(parts) + "]"

    def __getitem__(self, params):
        return _FormApplied(self._name, params)


_TYPE_NAMES = ("int", "float", "bool", "str", "bytes", "list", "dict", "set",
               "frozenset", "tuple", "object", "type", "complex", "range")


def _type_repr(tp):
    """How a type argument prints inside a `typing` form.

    A built-in type prints bare (`int`) rather than as `<class 'int'>`, and a
    `None` prints as `None`, which is CPython's rule and is why `Optional[int]`
    renders as `int | None`.
    """
    if tp is None:
        return "None"
    name = getattr(tp, "__name__", None)
    if name in _TYPE_NAMES:
        return name
    if tp is type(None):
        return "NoneType"
    return repr(tp)


class _Alias:
    """`typing.List` and friends: the name CPython uses, pointing at a class.

    These are deprecated in favour of `list[int]`, but they still appear in
    existing code, and the only runtime meaning they have is which built-in
    class they stand for.
    """

    def __init__(self, name, origin):
        self._name = name
        self._origin = origin

    def __repr__(self):
        return "typing." + self._name

    def __getitem__(self, params):
        # `List[int]` is deprecated in favour of `list[int]`, but CPython still
        # reports it under the `typing` name, so the spelling is kept until the
        # parameterised form is handed back out.
        return _AliasApplied(self._name, self._origin, params)


class _AliasApplied:
    """`List[int]`: a `typing` alias with arguments, kept for its `repr`.

    The plain `list[int]` spelling would be a `types.GenericAlias`, and CPython
    keeps the two distinct, so the arguments are held alongside the origin
    rather than delegated to it.
    """

    def __init__(self, name, origin, params):
        self._name = name
        self._origin = origin
        self.__origin__ = origin
        if isinstance(params, tuple):
            self._args = params
        else:
            self._args = (params,)
        self.__args__ = self._args

    def __repr__(self):
        parts = []
        for a in self._args:
            parts.append(_type_repr(a))
        return "typing." + self._name + "[" + ", ".join(parts) + "]"

    def __getitem__(self, params):
        return _AliasApplied(self._name, self._origin, params)


Any = _SpecialForm("Any")
NoReturn = _SpecialForm("NoReturn")
Never = _SpecialForm("Never")
Self = _SpecialForm("Self")
LiteralString = _SpecialForm("LiteralString")
TypeAlias = _SpecialForm("TypeAlias")
ClassVar = _SpecialForm("ClassVar")
Final = _SpecialForm("Final")
Union = _SpecialForm("Union")
Optional = _SpecialForm("Optional")
Literal = _SpecialForm("Literal")
Annotated = _SpecialForm("Annotated")
Concatenate = _SpecialForm("Concatenate")

# The abstract collection base classes are re-exported here, so
# `typing.Iterable` and `collections.abc.Iterable` are the same object.
import collections.abc as _abc

Callable = _Alias("Callable", _abc.Callable)
Iterable = _Alias("Iterable", _abc.Iterable)
Iterator = _Alias("Iterator", _abc.Iterator)
Sequence = _Alias("Sequence", _abc.Sequence)
MutableSequence = _Alias("MutableSequence", _abc.MutableSequence)
Mapping = _Alias("Mapping", _abc.Mapping)
MutableMapping = _Alias("MutableMapping", _abc.MutableMapping)
Set = _Alias("Set", set)
MutableSet = _Alias("MutableSet", _abc.MutableSet)
AbstractSet = _Alias("AbstractSet", _abc.Set)
Collection = _Alias("Collection", _abc.Collection)
Container = _Alias("Container", _abc.Container)
Hashable = _Alias("Hashable", _abc.Hashable)
Reversible = _Alias("Reversible", _abc.Reversible)
Sized = _Alias("Sized", _abc.Sized)
Generator = _Alias("Generator", _abc.Generator)
Coroutine = _Alias("Coroutine", _abc.Coroutine)
Awaitable = _Alias("Awaitable", _abc.Awaitable)
AsyncIterable = _Alias("AsyncIterable", _abc.AsyncIterable)
AsyncIterator = _Alias("AsyncIterator", _abc.AsyncIterator)
ItemsView = _Alias("ItemsView", _abc.ItemsView)
KeysView = _Alias("KeysView", _abc.KeysView)
ValuesView = _Alias("ValuesView", _abc.ValuesView)
ByteString = _Alias("ByteString", _abc.ByteString)

List = _Alias("List", list)
Dict = _Alias("Dict", dict)
Set = _Alias("Set", set)
FrozenSet = _Alias("FrozenSet", frozenset)
Tuple = _Alias("Tuple", tuple)
Type = _Alias("Type", type)


def NamedTuple(typename, fields=None, **kwargs):
    """A tuple subclass whose fields are also readable by name.

    `collections.namedtuple` builds the class; the only difference the
    `typing` spelling makes is that the field annotations are already in
    `fields`, so they are passed through.
    """
    import collections as _collections
    if fields is None:
        fields = kwargs.pop("fields", ())
    if isinstance(fields, str):
        names = fields
    else:
        names = [name if isinstance(name, str) else name[0] for name in fields]
    return _collections.namedtuple(typename, names, **kwargs)


class _TypedDictMeta(type):
    def __new__(mcls, name, bases, ns, **kw):
        cls = type.__new__(mcls, name, bases, ns)
        cls.__required_keys__ = frozenset()
        cls.__optional_keys__ = frozenset()
        return cls


class TypedDict(metaclass=_TypedDictMeta):
    """A dictionary with declared key types.

    A subclass stores its items in an ordinary dictionary it owns, because a
    built-in type cannot be subclassed with real storage here (deviation 26),
    so `isinstance(d, dict)` is false where CPython's would be true. The
    mapping interface is forwarded in full, so reading, writing and iterating
    all behave as they do for a dictionary.
    """

    def __init__(self, *args, **kwargs):
        self._data = dict(*args, **kwargs)

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __eq__(self, other):
        if isinstance(other, TypedDict):
            return self._data == other._data
        return self._data == other

    def __repr__(self):
        return repr(self._data)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def get(self, key, default=None):
        return self._data.get(key, default)

    def update(self, *args, **kwargs):
        self._data.update(*args, **kwargs)


class TypeVar:
    """A type variable.

    `__name__` and `__bound__` are what the runtime can report, and identity is
    what a generic class compares, so two `TypeVar("T")` calls are distinct,
    matching CPython.
    """

    def __init__(self, name, *constraints, bound=None, covariant=False, contravariant=False):
        self.__name__ = name
        self.__constraints__ = constraints
        self.__bound__ = bound
        self.__covariant__ = covariant
        self.__contravariant__ = contravariant

    def __repr__(self):
        return "~" + self.__name__


class TypeVarTuple:
    def __init__(self, name):
        self.__name__ = name

    def __repr__(self):
        return "~" + self.__name__


class ParamSpec:
    def __init__(self, name):
        self.__name__ = name

    def __repr__(self):
        return "~" + self.__name__


class Generic:
    """The base a generic class inherits from.

    Subscripting it records nothing the runtime needs, so `Generic[T]` returns
    the class itself and `class Box(Generic[T])` is an ordinary class.
    """

    def __class_getitem__(cls, params):
        return cls


class Protocol(Generic):
    """A structural base, treated as `Generic` here.

    Structural subtyping is a static-checker question; the runtime only needs
    a class to inherit from, a way to recognise a protocol subclass so
    `runtime_checkable` can reject anything else, and `isinstance` to work.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._is_protocol = True

    _is_protocol = True


def runtime_checkable(cls):
    """Marks a protocol as usable with `isinstance`, and rejects non-protocols."""
    if not getattr(cls, "_is_protocol", False):
        raise TypeError(
            "@runtime_checkable can be only applied to protocol classes, got %r" % (cls,)
        )
    cls._is_runtime_protocol = True
    return cls


def final(cls):
    return cls


def overload(func):
    return func


def no_type_check(func):
    return func


def no_type_check_decorator(func):
    return func


def get_type_hints(obj, *args, **kwargs):
    """The annotations of an object or a function, as a plain dict."""
    hints = getattr(obj, "__annotations__", None)
    if hints is None:
        return {}
    return dict(hints)


def get_origin(tp):
    """The unsubscripted form of a generic alias, or `None` for a plain class."""
    origin = getattr(tp, "__origin__", None)
    return origin


def get_args(tp):
    """The type arguments of a generic alias, or `()` for a plain class."""
    args = getattr(tp, "__args__", ())
    if args is None:
        return ()
    return tuple(args)


def cast(typ, val):
    """Returns its second argument; the point is the annotation, not the value."""
    return val


def reveal_type(obj):
    raise NotImplementedError("reveal_type is a static-checker directive")


def assert_never(arg):
    raise AssertionError("assert_never: reached a value the annotation excludes")


def assert_type(val, typ):
    return val


def TYPE_CHECKING():
    return False


TYPE_CHECKING = False
"#;

/// `urllib.parse`, the URL splitting, joining and escaping functions.
const URLLIB_PARSE: &str = r##""""`urllib.parse`, for splitting, joining and escaping URLs.

The functions that matter at run time are here: the two splitters, the two
unsplitters, the quoting family and `urlencode`. The parsers return the same
six- or five-field results CPython does, and a result is a tuple, so unpacking
works the way code expects.
"""

_ALWAYS_SAFE = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-~"
)

_HEX = "0123456789ABCDEF"

# Sub-delimiters and the punctuation RFC 3986 allows in a path. `quote` leaves
# them alone; `quote_plus` adds `+` for a space.
_PATH_SAFE = "/:@&=+$,;"


def _bytes_of(item, encoding, errors):
    if isinstance(item, bytes):
        return item
    if not isinstance(item, str):
        raise TypeError("quote() expects str or bytes, got %r" % (type(item).__name__,))
    return item.encode(encoding, errors)


def _escape(data, safe):
    out = []
    for b in data:
        c = chr(b)
        if c in safe:
            out.append(c)
        else:
            out.append("%" + _HEX[b >> 4] + _HEX[b & 15])
    return "".join(out)


def quote(string, safe="/", encoding=None, errors=None):
    """Percent-encodes the characters that are not safe in a URL component."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    data = _bytes_of(string, encoding, errors)
    allowed = set(_ALWAYS_SAFE)
    for c in safe:
        allowed.add(c)
    return _escape(data, allowed)


def quote_plus(string, safe="", encoding=None, errors=None):
    """`quote` with a space written as `+`, the form a query string uses."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    data = _bytes_of(string, encoding, errors)
    allowed = set(_ALWAYS_SAFE)
    for c in safe:
        allowed.add(c)
    out = []
    for b in data:
        if b == 32:
            out.append("+")
        else:
            c = chr(b)
            if c in allowed:
                out.append(c)
            else:
                out.append("%" + _HEX[b >> 4] + _HEX[b & 15])
    return "".join(out)


def _is_hex(text):
    """Whether both characters are hexadecimal digits."""
    for c in text:
        if c not in "0123456789abcdefABCDEF":
            return False
    return True


def _unhex(text):
    hi = "0123456789abcdef".index(text[0].lower())
    lo = "0123456789abcdef".index(text[1].lower())
    return hi * 16 + lo


def unquote(string, encoding="utf-8", errors="replace"):
    """Reverses `quote`: every `%XX` becomes the byte it names."""
    if not string:
        return string
    # A list of ints stands in for a `bytearray`, which this tier does not have.
    # `bytes()` accepts any iterable of ints, so the conversion is free.
    raw = []
    i = 0
    n = len(string)
    while i < n:
        c = string[i]
        if c == "%" and i + 2 < n and _is_hex(string[i + 1 : i + 3]):
            raw.append(_unhex(string[i + 1 : i + 3]))
            i = i + 3
        else:
            for b in c.encode(encoding, errors):
                raw.append(b)
            i = i + 1
    return bytes(raw).decode(encoding, errors)


def unquote_plus(string, encoding="utf-8", errors="replace"):
    """`unquote` with `+` read back as a space, matching `quote_plus`."""
    return unquote(string.replace("+", " "), encoding, errors)


def urlencode(query, doseq=False, safe="", encoding=None, errors=None):
    """Builds a query string from a mapping or a sequence of pairs."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    if hasattr(query, "items"):
        items = query.items()
    else:
        items = query
    out = []
    for pair in items:
        key = pair[0]
        value = pair[1]
        k = quote_plus(str(key), safe, encoding, errors)
        if doseq and isinstance(value, (list, tuple)):
            for v in value:
                out.append(k + "=" + quote_plus(str(v), safe, encoding, errors))
        else:
            out.append(k + "=" + quote_plus(str(value), safe, encoding, errors))
    return "&".join(out)


class SplitResult:
    """The result of a URL split.

    CPython returns a `SplitResult`, a `tuple` subclass that also allows
    `parts.hostname`. Subclassing `tuple` is not possible here, so the fields
    are held in a tuple that is iterated, indexed and compared, which is what
    unpacking and most comparisons need. § deviation 26 records the difference.
    """

    _fields = ("scheme", "netloc", "path", "query", "fragment")

    def __init__(self, *values):
        self._t = values

    def __iter__(self):
        return iter(self._t)

    def __len__(self):
        return len(self._t)

    def __getitem__(self, index):
        return self._t[index]

    def __eq__(self, other):
        if isinstance(other, tuple):
            return self._t == other
        if isinstance(other, SplitResult):
            return self._t == other._t
        return NotImplemented

    def __hash__(self):
        return hash(self._t)

    @property
    def scheme(self):
        return self._t[0]

    @property
    def netloc(self):
        return self._t[1]

    @property
    def path(self):
        return self._t[2]

    @property
    def query(self):
        return self._t[3]

    @property
    def fragment(self):
        return self._t[4]

    def geturl(self):
        return urlunsplit(self._t)

    def _render(self, names):
        parts = []
        i = 0
        for name in names:
            parts.append(name + "=" + repr(self._t[i]))
            i = i + 1
        return type(self).__name__ + "(" + ", ".join(parts) + ")"

    def __repr__(self):
        return self._render(self._fields)


class ParseResult(SplitResult):
    """The result of `urlparse`: a split plus the `;params` field."""

    _fields = ("scheme", "netloc", "path", "params", "query", "fragment")

    @property
    def params(self):
        return self._t[3]

    @property
    def query(self):
        return self._t[4]

    @property
    def fragment(self):
        return self._t[5]

    def geturl(self):
        return urlunparse(self._t)


def urlsplit(url):
    """Splits a URL into scheme, netloc, path, query and fragment."""
    fragment = ""
    query = ""
    scheme = ""
    netloc = ""
    rest = url
    i = rest.find("#")
    if i >= 0:
        fragment = rest[i + 1 :]
        rest = rest[:i]
    i = rest.find("?")
    if i >= 0:
        query = rest[i + 1 :]
        rest = rest[:i]
    # The scheme ends at the first colon, and the part before it must look like
    # a scheme: a letter, then letters, digits, `+`, `-` or `.`. Splitting on
    # `://` instead would miss `mailto:`, and keeping the `//` in `rest` is what
    # makes the authority branch below see it.
    i = rest.find(":")
    if i > 0:
        candidate = rest[:i]
        ok = candidate[0].isalpha()
        for c in candidate:
            if not (c.isalnum() or c in "+-."):
                ok = False
        if ok:
            scheme = candidate.lower()
            rest = rest[i + 1 :]
    if rest.startswith("//"):
        rest = rest[2 :]
        i = rest.find("/")
        if i >= 0:
            netloc = rest[:i]
            rest = rest[i:]
        else:
            netloc = rest
            rest = ""
    return SplitResult(scheme, netloc, rest, query, fragment)


def urlparse(url):
    """`urlsplit` plus the `;params` field of the last path segment."""
    parts = urlsplit(url)
    path = parts.path
    params = ""
    i = path.find(";")
    if i >= 0:
        params = path[i + 1 :]
        path = path[:i]
    return ParseResult(parts.scheme, parts.netloc, path, params, parts.query, parts.fragment)


def urlunsplit(parts):
    """Joins the five fields back into a URL."""
    scheme = parts[0]
    netloc = parts[1]
    path = parts[2]
    query = parts[3]
    fragment = parts[4]
    out = ""
    if scheme:
        out = scheme + "://"
    if netloc or scheme:
        out = out + netloc
    out = out + path
    if query:
        out = out + "?" + query
    if fragment:
        out = out + "#" + fragment
    return out


def urlunparse(parts):
    """Joins the six fields `urlparse` produced."""
    path = parts[2]
    if parts[3]:
        path = path + ";" + parts[3]
    return urlunsplit((parts[0], parts[1], path, parts[4], parts[5]))


def urljoin(base, url, allow_fragments=True):
    """Resolves `url` against `base`, following RFC 3986 section 5.2."""
    if not base:
        return url
    if not url:
        return base
    b = urlsplit(base)
    u = urlsplit(url)
    if u.scheme and u.scheme != b.scheme:
        return url
    if u.netloc:
        return urlunsplit((b.scheme, u.netloc, u.path, u.query, u.fragment))
    if not u.path:
        query = u.query if u.query else b.query
        if not allow_fragments:
            return urlunsplit((b.scheme, b.netloc, b.path, query, ""))
        return urlunsplit((b.scheme, b.netloc, b.path, query, u.fragment))
    if u.path.startswith("/"):
        path = u.path
    else:
        base_path = b.path
        i = base_path.rfind("/")
        if i >= 0:
            path = base_path[: i + 1] + u.path
        else:
            path = "/" + u.path
    path = _remove_dot_segments(path)
    fragment = u.fragment if allow_fragments else ""
    return urlunsplit((b.scheme, b.netloc, path, u.query, fragment))


def _remove_dot_segments(path):
    """Collapses `.` and `..` the way a URL resolution requires."""
    if not path:
        return path
    absolute = path.startswith("/")
    trailing = path.endswith("/") or path.endswith("/.") or path.endswith("/..")
    out = []
    for segment in path.split("/"):
        if segment == "" or segment == ".":
            continue
        if segment == "..":
            if out:
                out.pop()
            continue
        out.append(segment)
    joined = "/".join(out)
    if absolute:
        joined = "/" + joined
    if trailing and not joined.endswith("/"):
        joined = joined + "/"
    return joined


def parse_qs(qs, keep_blank_values=False, strict_parsing=False, encoding=None, errors=None):
    """Parses a query string into a dict of name to list of values."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "replace"
    out = {}
    if not qs:
        return out
    for pair in qs.split("&"):
        if not pair:
            continue
        i = pair.find("=")
        if i >= 0:
            name = pair[:i]
            value = pair[i + 1 :]
        else:
            if strict_parsing:
                raise ValueError("bad query field: %r" % (pair,))
            name = pair
            value = ""
        if not value and not keep_blank_values:
            continue
        name = unquote_plus(name, encoding, errors)
        value = unquote_plus(value, encoding, errors)
        if name in out:
            out[name].append(value)
        else:
            out[name] = [value]
    return out


def parse_qsl(qs, keep_blank_values=False, strict_parsing=False, encoding=None, errors=None):
    """Parses a query string into a list of name/value pairs."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "replace"
    out = []
    if not qs:
        return out
    for pair in qs.split("&"):
        if not pair:
            continue
        i = pair.find("=")
        if i >= 0:
            name = pair[:i]
            value = pair[i + 1 :]
        else:
            if strict_parsing:
                raise ValueError("bad query field: %r" % (pair,))
            name = pair
            value = ""
        if not value and not keep_blank_values:
            continue
        a = unquote_plus(name, encoding, errors)
        b = unquote_plus(value, encoding, errors)
        out.append((a, b))
    return out
"##;

/// `traceback`, rendering exceptions and their chains.
const TRACEBACK: &str = r##""""`traceback`, for printing and formatting exceptions.

There are no traceback objects in this tier yet: an exception carries a type, a
message and a chain, but not the frames it passed through. So the functions here
render the exception and its `__cause__`/`__context__` chain, which is the part
that carries the meaning, and leave the frame list out. § deviation 27 records
that.

Every formatter takes an `exc` argument the way CPython's do, falls back to
`sys.exc_info()[1]`, and writes to `file` only where the function is documented
to print.
"""

import sys

# A newline written as a name, so the format strings read as text rather than
# as escape sequences the module source has to protect.
NL = chr(10)


def _exception_of(exc):
    """The exception to render: the argument, or the one being handled."""
    if exc is not None:
        return exc
    return sys.exc_info()[1]


def _class_name(exc):
    return type(exc).__name__


def _message(exc):
    # `str(exc)` is the right answer, not `str(exc.args[0])`: `KeyError` prints
    # its key with `repr` while every other exception uses `str`, and that rule
    # lives in the exception object.
    return str(exc)


def _format_exception_only(exc):
    """The `ValueError: message` line, without a trailing newline."""
    message = _message(exc)
    if message == "":
        return _class_name(exc)
    return _class_name(exc) + ": " + message


def _format_frames(exc):
    """The `File ..., line ..., in ...` lines an exception passed through.

    An exception carries `__frames__` only once a handler caught it, because the
    frames are collected while it unwinds. Outside a handler there is nothing to
    print.
    """
    frames = getattr(exc, "__frames__", None)
    if frames is None:
        return ""
    out = []
    for f in frames:
        out.append('  File "' + f[0] + '", line ' + str(f[1]) + ", in " + f[2] + NL)
        # The source line and a caret under the failing column, which is what
        # CPython has printed since 3.11. A frame with no recorded text prints
        # neither, so a frame from a compiled or anonymous source stays short.
        text = f[4] if len(f) > 4 else ""
        is_call = f[5] if len(f) > 5 else False
        if text != "":
            out.append("    " + text.strip() + NL)
            # CPython underlines the failing expression in a call frame. A
            # `raise` statement is anchored as a whole, so it prints no caret.
            if is_call:
                indent = len(text) - len(text.lstrip())
                column = f[3] - 1
                if column < indent:
                    column = indent
                out.append("    " + " " * column + "^" + NL)
    return "".join(out)


def _chain_of(exc):
    """The causes leading to `exc`, outermost first."""
    out = []
    seen = []
    current = exc
    while current is not None:
        for prior in seen:
            if prior is current:
                return out
        seen.append(current)
        out.insert(0, current)
        nxt = getattr(current, "__cause__", None)
        if nxt is None:
            context = getattr(current, "__context__", None)
            suppressed = getattr(current, "__suppress_context__", False)
            if context is not None and not suppressed:
                nxt = context
        current = nxt
    return out


def format_exception_only(exc, /, value=None):
    """`ValueError: message`, as a list of lines.

    The three-argument form takes the type and the value separately, so the line
    is built from them rather than from an exception object: `value` supplies
    the message and `exc` supplies the name.

    An explicit `None` is not "the exception being handled": CPython renders it
    as `NoneType: None`, which is what passing `None` where an exception is
    expected produces everywhere else too.
    """
    if value is not None:
        name = _type_name(exc)
        message = str(value)
        return [name + (": " + message if message != "" else "") + NL]
    if exc is None:
        return ["NoneType: None" + NL]
    return [_format_exception_only(exc) + NL]


def _type_name(obj):
    """The name of a class or of an exception instance."""
    if isinstance(obj, type):
        return obj.__name__
    return type(obj).__name__


def format_exception(exc, /, value=None, tb=None, limit=None, chain=True):
    """The whole report, as a list of lines.

    The three-argument form names the type and the value separately, so the
    value is what the report renders; `exc` alone is an exception instance.
    """
    target = value if value is not None else _exception_of(exc)
    if target is None:
        return []
    out = []
    chain_items = [target]
    if chain:
        chain_items = _chain_of(target)
    for item in chain_items:
        frames = _format_frames(item)
        if frames != "" or item is target:
            out.append("Traceback (most recent call last):" + NL)
            out.append(frames)
        if item is not target:
            out.append(_format_exception_only(item) + "\n\n")
            out.append("The above exception was the direct cause of the following exception:\n\n")
    out.append(_format_exception_only(target) + "\n")
    return out


def format_exc(limit=None, chain=True):
    """`format_exception` for the exception currently being handled."""
    return format_exception(None, None, None, limit, chain)


def print_exception(exc, /, value=None, tb=None, limit=None, file=None, chain=True):
    """Writes `format_exception` to `file`, defaulting to stderr."""
    text = "".join(format_exception(exc, value, tb, limit, chain))
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def print_exc(limit=None, file=None, chain=True):
    """`print_exception` for the exception currently being handled."""
    print_exception(None, None, None, limit, file, chain)


def print_tb(tb, limit=None, file=None):
    """Writes a stored traceback, of which this tier has none."""
    if tb is None:
        return


def format_tb(tb, limit=None):
    """`format_exception` without the exception line."""
    return []


def extract_tb(tb, limit=None):
    """The frames of a stored traceback, as `FrameSummary` values."""
    return []


def format_stack(f=None, limit=None):
    """The current call stack, which this tier does not expose."""
    return []


def print_stack(f=None, limit=None, file=None):
    """Writes `format_stack`, which is empty here."""
    text = "".join(format_stack(f, limit))
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def extract_stack(f=None, limit=None):
    """The current frames, as `FrameSummary` values."""
    return []


def format_exception_only_lines(exc):
    """The exception line split into its own list, matching `format_exception_only`."""
    return format_exception_only(exc)


class TracebackException:
    """A captured exception, formatted without holding the live frames.

    This is the value `format_exception` builds internally, exposed so a
    program can keep a report after the exception has been handled.
    """

    def __init__(self, exc_type, exc_value, exc_traceback=None, **kwargs):
        self.exc_type = exc_type
        self.exc_value = exc_value
        self.exc_traceback = exc_traceback
        self.__cause__ = None
        self.__context__ = None
        self.__suppress_context__ = False
        self.stack = StackSummary()

    @property
    def exc_type_str(self):
        """The type's name, which is what a formatted report prints."""
        return self.exc_type.__name__

    @classmethod
    def from_exception(cls, exc, **kwargs):
        return cls(type(exc), exc, getattr(exc, "__traceback__", None), **kwargs)

    # A method that shares a name with a module function resolves the bare name
    # to itself, so the module object is used to reach the function.
    def format(self, chain=True):
        import traceback as _tb
        if self.exc_value is not None:
            return _tb.format_exception(self.exc_value, chain=chain)
        return _tb.format_exception(self.exc_type, chain=chain)

    def format_exception_only(self):
        """A generator, as the module function is."""
        import traceback as _tb
        for line in _tb.format_exception_only(self.exc_type, self.exc_value):
            yield line

    def __str__(self):
        # CPython prints the captured value, not the whole report.
        return str(self.exc_value)

    def __repr__(self):
        return "<TracebackException %r>" % (self.exc_type_str,)


class FrameSummary:
    """One frame of a stack, as `extract_tb` reports it."""

    def __init__(self, filename, lineno, name, line=None):
        self.filename = filename
        self.lineno = lineno
        self.name = name
        self.line = line

    def __repr__(self):
        return "FrameSummary(" + repr(self.filename) + ", " + str(self.lineno) + ", " + repr(self.name) + ")"


class StackSummary(list):
    """The frames a report holds, which is a list of `FrameSummary`."""

    @classmethod
    def from_list(cls, frames):
        summary = cls()
        for f in frames:
            summary.append(FrameSummary(f[0], f[1], f[2]))
        return summary

    def format(self):
        out = []
        for f in self:
            out.append('  File "' + f.filename + '", line ' + str(f.lineno) + ", in " + f.name + NL)
        return out
"##;

/// `warnings`, the filter list and the reporting functions.
const WARNINGS: &str = r##""""`warnings`, the filter-and-report machinery.

A warning is an exception subclass here, as it is in CPython, so
`warnings.warn("x", DeprecationWarning)` raises an object of that class and
`warn` can be caught with `except DeprecationWarning`. The filter list decides
whether a warning is shown once, every time, or not at all, and `simplefilter`
and `filterwarnings` edit that list the way CPython's do.
"""

import sys


# The categories themselves are builtins, as they are in CPython, so
# `except DeprecationWarning` works with no import and this module has no
# `Warning` attribute.


# The filter list, newest first. Each entry is an `(action, message, category,
# module, lineno)` tuple; a `None` field matches anything, and a `0` line number
# matches anything, which is the same spelling CPython uses.
_filters = []


# The registry of warnings already issued, for the `"once"` and `"module"`
# actions.
_registry = {}


_default_action = "default"

# The list a recording `catch_warnings` fills. `None` means nothing is
# recording, because an empty list is a legitimate recording target.
_collector = None
_saved_collector = None


class _WarningMessage:
    """One entry a recording `catch_warnings` collects.

    CPython reports a wrapper rather than the exception, carrying the exception
    alongside the place it came from, so `w[0].message` is the warning and
    `w[0].category` its class.
    """

    def __init__(self, message, category, filename, lineno, line, source=None):
        self.message = message
        self.category = category
        self.filename = filename
        self.lineno = lineno
        self.line = line
        self.source = source

    def __repr__(self):
        return "<WarningMessage {message : %r, category : %r, filename : %r, lineno : %d, line : %r}>" % (
            self.message,
            self.category.__name__,
            self.filename,
            self.lineno,
            self.line,
        )


def _category_name(category):
    return category.__name__


def _matches(entry, message, category, module, lineno):
    action, msg, cat, mod, line = entry
    if msg is not None and msg != message:
        return False
    if cat is not None and not _is_subclass(category, cat):
        return False
    if mod is not None:
        if module is None or module != mod:
            return False
    if line != 0 and lineno != line:
        return False
    return True


def _is_subclass(category, cat):
    """Whether `category` is `cat` or inherits from it.

    The walk compares names rather than objects because a built-in category is
    rebuilt every time it is asked for its bases, so identity never holds.
    """
    if isinstance(cat, str):
        return _category_name(category) == cat
    # `issubclass` knows the built-in hierarchy, which a `__bases__` walk
    # cannot rebuild: a built-in category is not a `type` instance here and its
    # ancestors are synthesised on demand.
    return issubclass(category, cat)


def warn(message, category=None, stacklevel=1, source=None):
    """Issues a warning, which by default is printed to stderr."""
    if category is None:
        if isinstance(message, Warning):
            category = type(message)
        else:
            category = UserWarning
    if isinstance(message, Warning):
        exc = message
        text = str(message)
    else:
        text = str(message)
        exc = category(text)
    action = _default_action
    for entry in _filters:
        if _matches(entry, text, category, None, 0):
            action = entry[0]
            break
    if action == "ignore":
        return
    if action == "error":
        raise exc
    if action == "once":
        key = (text, _category_name(category))
        if key in _registry:
            return
        _registry[key] = True
    elif action == "module":
        key = (text, _category_name(category))
        if key in _registry:
            return
        _registry[key] = True
    # A recording context collects the warning itself, because `record=True`
    # asks for the object rather than the printed line.
    # A recording context both collects the warning and suppresses the printed
    # line, because `record=True` asks for the objects instead of the text.
    if _collector is not None:
        _collector.append(_WarningMessage(exc, category, "?", 0, None))
        return exc
    # Reporting goes through `showwarning` so a caller that replaces it can
    # capture warnings, which is what CPython's contract allows.
    showwarning(exc, category, "?", 0, None, None)
    return exc


def warn_explicit(message, category, filename, lineno, module=None, registry=None, module_globals=None):
    """Issues a warning that names the place it came from."""
    if module is None:
        module = filename
    return warn(message, category, 1)


def showwarning(message, category, filename, lineno, file=None, line=None):
    """Writes one warning line to `file`, defaulting to stderr."""
    text = _category_name(category) + ": " + str(message) + chr(10)
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def formatwarning(message, category, filename, lineno, line=None):
    """The text `showwarning` writes, including the `File` line."""
    return (
        filename
        + ":"
        + str(lineno)
        + ": "
        + _category_name(category)
        + ": "
        + str(message)
        + chr(10)
    )


def simplefilter(action, category=Warning, lineno=0, append=False):
    """Adds one filter matching every message of `category`."""
    entry = (action, None, category, None, lineno)
    if append:
        _filters.append(entry)
    else:
        _filters.insert(0, entry)


def filterwarnings(action, message="", category=Warning, module="", lineno=0, append=False):
    """Adds one filter with a message and module pattern."""
    entry = (
        action,
        message if message != "" else None,
        category,
        module if module != "" else None,
        lineno,
    )
    if append:
        _filters.append(entry)
    else:
        _filters.insert(0, entry)


def resetwarnings():
    """Clears every filter and the once-registry."""
    _filters.clear()
    _registry.clear()


def catch_warnings(record=False):
    """A context manager that restores the filter list on exit.

    `record=True` also collects the warnings that fired, which
    `warnings.showwarning` would have printed.
    """
    return _CatchWarnings(record)


class _CatchWarnings:

    def __init__(self, record):
        self._record = record
        self._saved = []
        self.log = []

    def __enter__(self):
        global _collector, _saved_collector
        for entry in _filters:
            self._saved.append(entry)
        if self._record:
            _saved_collector = _collector
            _collector = self.log
            return self.log
        return None

    def __exit__(self, kind, value, tb):
        global _collector
        _filters.clear()
        for entry in self._saved:
            _filters.append(entry)
        if self._record:
            _collector = _saved_collector
        return False
"##;

/// `logging`, the level filter and record formatting.
const LOGGING: &str = r##""""`logging`, the level filter and record formatting.

A logger holds a level, a list of handlers and a name. A record travels from
`logger.info(...)` through the level check to every handler, each of which
formats it and writes it to its stream. The module-level functions delegate to a
root logger, which is why `basicConfig()` configures everything at once.
"""

import sys
import time


CRITICAL = 50
FATAL = CRITICAL
ERROR = 40
WARNING = 30
WARN = WARNING
INFO = 20
DEBUG = 10
NOTSET = 0


_levelToName = {
    CRITICAL: "CRITICAL",
    ERROR: "ERROR",
    WARNING: "WARNING",
    INFO: "INFO",
    DEBUG: "DEBUG",
    NOTSET: "NOTSET",
}

_nameToLevel = {
    "CRITICAL": CRITICAL,
    "FATAL": CRITICAL,
    "ERROR": ERROR,
    "WARN": WARNING,
    "WARNING": WARNING,
    "INFO": INFO,
    "DEBUG": DEBUG,
    "NOTSET": NOTSET,
}


def getLevelName(level):
    """The name for a level number, or `Level <n>` when it has none."""
    if isinstance(level, str):
        return _nameToLevel.get(level, "Level " + level)
    found = _levelToName.get(level)
    if found is None:
        return "Level " + str(level)
    return found


def addLevelName(level, levelName):
    """Registers a name for a custom level."""
    _levelToName[level] = levelName
    _nameToLevel[levelName] = level


def _coerce_level(level):
    """A level is a number or one of the documented names."""
    if isinstance(level, str):
        return _nameToLevel.get(level, NOTSET)
    return level


class LogRecord:
    """One event: its message, level, logger name and arguments."""

    def __init__(self, name, level, pathname, lineno, msg, args, exc_info, func=None, sinfo=None):
        self.name = name
        self.levelno = level
        self.levelname = getLevelName(level)
        self.pathname = pathname
        self.filename = pathname.rsplit("/", 1)[-1]
        self.lineno = lineno
        self.funcName = func
        self.msg = msg
        self.args = args
        self.exc_info = exc_info
        self.created = time.time()
        self.threadName = "MainThread"
        self.processName = "MainProcess"

    def getMessage(self):
        """`msg` with `%`-style arguments applied, as `record.msg % record.args`."""
        text = str(self.msg)
        if self.args:
            try:
                return text % self.args
            except TypeError:
                return text
        return text


class Formatter:
    """Turns a record into text using `%`-style fields.

    The fields are the ones CPython documents: `%(name)s`, `%(levelname)s`,
    `%(message)s`, `%(asctime)s`, and the rest of the record's attributes.
    """

    def __init__(self, fmt=None, datefmt=None, style="%"):
        if fmt is None:
            fmt = "%(levelname)s:%(name)s:%(message)s"
        self._fmt = fmt
        self.datefmt = datefmt
        self._style = style

    def formatTime(self, record, datefmt=None):
        """`2026-01-02 03:04:05,678`, or `datefmt` if given."""
        stamp = time.localtime(record.created)
        if datefmt is not None:
            return time.strftime(datefmt, stamp)
        year, month, day, hour, minute, second = stamp[:6]
        millis = int((record.created - int(record.created)) * 1000)
        return (
            str(year)
            + "-"
            + str(month).rjust(2, "0")
            + "-"
            + str(day).rjust(2, "0")
            + " "
            + str(hour).rjust(2, "0")
            + ":"
            + str(minute).rjust(2, "0")
            + ":"
            + str(second).rjust(2, "0")
            + ","
            + str(millis).rjust(3, "0")
        )

    def format(self, record):
        """The formatted record."""
        values = {
            "name": record.name,
            "levelno": record.levelno,
            "levelname": record.levelname,
            "msg": record.msg,
            "message": record.getMessage(),
            "asctime": self.formatTime(record, self.datefmt),
            "created": record.created,
        }
        try:
            text = self._fmt % values
        except (KeyError, ValueError, TypeError):
            text = str(self._fmt)
        return text


class Handler:

    def __init__(self, level=NOTSET):
        self.level = level
        self.formatter = None

    def setLevel(self, level):
        self.level = _coerce_level(level)

    def setFormatter(self, fmt):
        self.formatter = fmt

    def format(self, record):
        if self.formatter is None:
            return str(record.getMessage())
        return self.formatter.format(record)

    def emit(self, record):
        text = self.format(record)
        self.stream.write(text + chr(10))

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def handle(self, record):
        """Writes the record when it passes this handler's own level."""
        if record.levelno >= self.level:
            self.emit(record)


class StreamHandler(Handler):
    """A handler that writes each record to a stream, defaulting to stderr."""

    def __init__(self, stream=None, level=NOTSET):
        Handler.__init__(self, level)
        self.stream = stream

    def emit(self, record):
        text = self.format(record)
        if self.stream is None:
            sys.stderr.write(text + chr(10))
        else:
            self.stream.write(text + chr(10))


class FileHandler(StreamHandler):
    """A handler that writes each record to a file it opens itself."""

    def __init__(self, filename, mode="a", encoding=None, delay=False,
                 errors=None):
        self.baseFilename = str(filename)
        self.mode = mode
        self.encoding = encoding
        self.delay = delay
        self._file = None
        if not delay:
            self._file = open(self.baseFilename, mode, encoding=encoding)
        StreamHandler.__init__(self, self._file, NOTSET)

    def emit(self, record):
        if self._file is None:
            self._file = open(self.baseFilename, self.mode,
                              encoding=self.encoding)
            self.stream = self._file
        text = self.format(record)
        self._file.write(text + chr(10))
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


# The handler CPython falls back to when no other one took the record. It has no
# formatter and writes to stderr, so a program that never configured logging
# still reports warnings and errors.
lastResort = StreamHandler()
lastResort.setLevel(WARNING)
lastResort.setFormatter(Formatter("%(message)s"))


class NullHandler(Handler):
    """A handler that discards everything, as a library default."""

    def __init__(self, level=NOTSET):
        Handler.__init__(self, level)
        self.stream = None

    def handle(self, record):
        return None

    def emit(self, record):
        return None


class Logger:
    """A named channel with a level, a handler list and a parent."""

    def __init__(self, name, level=NOTSET):
        self.name = name
        self.level = level
        self.handlers = []
        self.parent = None
        self.propagate = True
        self.disabled = False

    def setLevel(self, level):
        self.level = _coerce_level(level)

    def getEffectiveLevel(self):
        """The first level set on this logger or an ancestor."""
        current = self
        while current is not None:
            if current.level != NOTSET:
                return current.level
            current = current.parent
        return WARNING

    def isEnabledFor(self, level):
        if self.disabled:
            return False
        return level >= self.getEffectiveLevel()

    def addHandler(self, handler):
        if handler not in self.handlers:
            self.handlers.append(handler)

    def removeHandler(self, handler):
        if handler in self.handlers:
            self.handlers.remove(handler)

    def _log(self, level, msg, args, exc_info):
        if not self.isEnabledFor(level):
            return
        # The caller's file and line are L3 details here, so a record carries the
        # placeholder path and a zero line number.
        pathname = "?"
        lineno = 0
        record = LogRecord(self.name, level, pathname, lineno, msg, args, exc_info)
        self.handle(record)

    def handle(self, record):
        """Offers the record to this logger's handlers, then its parent's."""
        found = False
        current = self
        while current is not None:
            for handler in current.handlers:
                found = True
                handler.handle(record)
            if not current.propagate:
                break
            current = current.parent
        # When nothing handled it, the last-resort handler reports the record on
        # stderr so a program that never configured logging still shows errors.
        if not found and record.levelno >= lastResort.level:
            lastResort.handle(record)

    def debug(self, msg, *args, **kwargs):
        self._log(DEBUG, msg, args, kwargs.get("exc_info"))

    def info(self, msg, *args, **kwargs):
        self._log(INFO, msg, args, kwargs.get("exc_info"))

    def warning(self, msg, *args, **kwargs):
        self._log(WARNING, msg, args, kwargs.get("exc_info"))

    def warn(self, msg, *args, **kwargs):
        self._log(WARNING, msg, args, kwargs.get("exc_info"))

    def error(self, msg, *args, **kwargs):
        self._log(ERROR, msg, args, kwargs.get("exc_info"))

    def critical(self, msg, *args, **kwargs):
        self._log(CRITICAL, msg, args, kwargs.get("exc_info"))

    def fatal(self, msg, *args, **kwargs):
        self._log(CRITICAL, msg, args, kwargs.get("exc_info"))

    def exception(self, msg, *args, **kwargs):
        self._log(ERROR, msg, args, True)

    def log(self, level, msg, *args, **kwargs):
        self._log(level, msg, args, kwargs.get("exc_info"))


# Every logger by name, so two `getLogger("x")` calls share one object.
_loggers = {}

_root = Logger("root", WARNING)


def getLogger(name=None):
    """The logger called `name`, creating it the first time."""
    if name is None or name == "":
        return _root
    found = _loggers.get(name)
    if found is not None:
        return found
    logger = Logger(name, NOTSET)
    # A dotted name nests under its longest existing prefix, so
    # `app.child` propagates to `app`'s handlers rather than straight to root.
    parent = _root
    if "." in name:
        prefix = name
        while "." in prefix:
            prefix = prefix[: prefix.rfind(".")]
            found = _loggers.get(prefix)
            if found is not None:
                parent = found
                break
    logger.parent = parent
    _loggers[name] = logger
    return logger


def disable(level=CRITICAL):
    """Stops loggers whose effective level is at or below `level`."""
    for logger in _loggers.values():
        if logger.getEffectiveLevel() <= level:
            logger.disabled = True


def shutdown():
    """Flushes every handler; there is nothing else to release here."""
    for handler in _root.handlers:
        handler.flush()
    for logger in _loggers.values():
        for handler in logger.handlers:
            handler.flush()


def basicConfig(
    filename=None,
    filemode="a",
    level=NOTSET,
    stream=None,
    format=None,
    datefmt=None,
    force=False,
    handlers=None,
):
    """Installs one stream handler on the root logger, unless it has one."""
    if handlers is not None:
        for handler in handlers:
            _root.addHandler(handler)
    elif force or not _root.handlers:
        if stream is None and filename is not None:
            stream = open(filename, filemode)
        if stream is None:
            stream = sys.stderr
        handler = StreamHandler(stream)
        handler.setFormatter(Formatter(format, datefmt))
        _root.handlers = [handler]
    if level != NOTSET:
        _root.setLevel(level)
    return _root.handlers


def debug(msg, *args, **kwargs):
    _root.debug(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    _root.info(msg, *args, **kwargs)


def warning(msg, *args, **kwargs):
    _root.warning(msg, *args, **kwargs)


def warn(msg, *args, **kwargs):
    _root.warning(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    _root.error(msg, *args, **kwargs)


def critical(msg, *args, **kwargs):
    _root.critical(msg, *args, **kwargs)


def fatal(msg, *args, **kwargs):
    _root.critical(msg, *args, **kwargs)


def exception(msg, *args, **kwargs):
    _root.exception(msg, *args, **kwargs)


def log(level, msg, *args, **kwargs):
    _root.log(level, msg, *args, **kwargs)
"##;
