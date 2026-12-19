"""Routines for manipulating RFC 2047 encoded words.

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
