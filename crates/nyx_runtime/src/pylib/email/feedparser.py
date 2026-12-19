"""FeedParser - An email feed parser.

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
