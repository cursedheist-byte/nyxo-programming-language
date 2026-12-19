"""Header encoding and decoding functionality."""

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
