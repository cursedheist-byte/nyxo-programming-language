"""Base64 content transfer encoding per RFCs 2045 to 2047.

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
