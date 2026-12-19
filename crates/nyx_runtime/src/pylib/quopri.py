"""Conversions to and from quoted-printable transport encoding, per RFC 1521."""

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
