"""Quoted-printable content transfer encoding, per RFC 2045 to RFC 2047.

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
