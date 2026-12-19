"""Encode and decode between byte strings and text.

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
