"""POSIX shell-style argument splitting.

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
