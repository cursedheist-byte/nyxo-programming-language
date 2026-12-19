"""A parser of RFC 5322 and MIME email messages."""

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
