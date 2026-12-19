"""Map character sets to the encoding their email representation needs."""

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
