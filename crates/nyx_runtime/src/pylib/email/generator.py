"""Classes to generate plain text from a message object tree."""

__all__ = ["Generator", "DecodedGenerator", "BytesGenerator"]

import re
import sys
import time
import random

from copy import deepcopy
from io import StringIO, BytesIO
from email.utils import _has_surrogates
from email.errors import HeaderWriteError

UNDERSCORE = "_"
NL = "\n"

NLCRE = re.compile(r"\r\n|\r|\n")
fcre = re.compile(r"^From ", re.MULTILINE)
NEWLINE_WITHOUT_FWSP = re.compile(r"\r\n[^ \t]|\r[^ \n\t]|\n[^ \t]")


class Generator:
    """Generates output from a Message object tree.

    The basic generator writes the message to a file object as plain text.
    """

    #
    # Public interface
    #

    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, *, policy=None):
        """Create the generator for message flattening.

        outfp is the file object to write to, and it needs a write method.
        mangle_from_ escapes From  lines in the body with a > when true,
        which is the default when no policy is given.  maxheaderlen is the
        longest a header may be before it is split; zero disables wrapping, and
        78 is what RFC 5322 section 2.1.1 recommends.  policy controls how
        the output is rendered; without it the policy of the message passed to
        flatten is used.
        """
        if mangle_from_ is None:
            mangle_from_ = True if policy is None else policy.mangle_from_
        self._fp = outfp
        self._mangle_from_ = mangle_from_
        self.maxheaderlen = maxheaderlen
        self.policy = policy

    def write(self, s):
        """Write a string to the output file."""
        self._fp.write(s)

    def flatten(self, msg, unixfrom=False, linesep=None):
        """Print the message tree rooted at msg to the output file.

        unixfrom forces a Unix From_ line before the first message, crafting
        a standard one when the message has none.  linesep is the newline to
        write; without it the policy decides.
        """
        # Data that comes straight from the message is written with write,
        # while data already converted and buffered is written with _fp, the
        # BytesGenerator having transformed it on the way into the buffer.
        policy = msg.policy if self.policy is None else self.policy
        if linesep is not None:
            policy = policy.clone(linesep=linesep)
        if self.maxheaderlen is not None:
            policy = policy.clone(max_line_length=self.maxheaderlen)
        self._NL = policy.linesep
        self._encoded_NL = self._encode(self._NL)
        self._EMPTY = ""
        self._encoded_EMPTY = self._encode(self._EMPTY)
        # The policy is cloned when a subpart is processed, so subparts pick up
        # the computed policy from self.policy rather than their own.
        old_gen_policy = self.policy
        old_msg_policy = msg.policy
        try:
            self.policy = policy
            msg.policy = policy
            if unixfrom:
                ufrom = msg.get_unixfrom()
                if not ufrom:
                    ufrom = "From nobody " + time.ctime(time.time())
                self.write(ufrom + self._NL)
            self._write(msg)
        finally:
            self.policy = old_gen_policy
            msg.policy = old_msg_policy

    def clone(self, fp):
        """Clone this generator with the same options onto fp."""
        return type(self)(fp, self._mangle_from_, None, policy=self.policy)

    #
    # Protected interface, undocumented.
    #

    def _new_buffer(self):
        """A fresh buffer to collect this message's body, then its headers."""
        return StringIO()

    def _encode(self, s):
        """Encode a string for the output file; bytes override this."""
        return s

    def _write_lines(self, lines):
        """Write lines, converting every newline to the policy's newline."""
        if not lines:
            return
        lines = NLCRE.split(lines)
        for line in lines[:-1]:
            self.write(line)
            self.write(self._NL)
        if lines[-1]:
            self.write(lines[-1])

    def _write(self, msg):
        # The headers cannot be written first, because a multipart message may
        # need a new boundary chosen from its body.  So the body is buffered by
        # the _handle_* method, which may then fix the Content-Type header, and
        # only then are the headers and the buffer written.
        oldfp = self._fp
        try:
            self._munge_cte = None
            self._fp = sfp = self._new_buffer()
            self._dispatch(msg)
        finally:
            self._fp = oldfp
            munge_cte = self._munge_cte
            del self._munge_cte
        # A re-encoded body means the message is copied before its headers are
        # fixed, so the caller's message is left alone.
        if munge_cte:
            msg = deepcopy(msg)
            if msg.get("content-transfer-encoding") is None:
                msg["Content-Transfer-Encoding"] = munge_cte[0]
            else:
                msg.replace_header("content-transfer-encoding", munge_cte[0])
            msg.replace_header("content-type", munge_cte[1])
        meth = getattr(msg, "_write_headers", None)
        if meth is None:
            self._write_headers(msg)
        else:
            meth(self)
        self._fp.write(sfp.getvalue())

    def _dispatch(self, msg):
        # The most specific handler wins: _handle_<type>_<subtype>, then
        # _handle_<type>, then the default body writer.
        main = msg.get_content_maintype()
        sub = msg.get_content_subtype()
        specific = UNDERSCORE.join((main, sub)).replace("-", "_")
        meth = getattr(self, "_handle_" + specific, None)
        if meth is None:
            generic = main.replace("-", "_")
            meth = getattr(self, "_handle_" + generic, None)
            if meth is None:
                meth = self._writeBody
        meth(msg)

    #
    # Default handlers
    #

    def _write_headers(self, msg):
        """Write every header, folded, then the blank line before the body."""
        for h, v in msg.raw_items():
            folded = self.policy.fold(h, v)
            if self.policy.verify_generated_headers:
                linesep = self.policy.linesep
                if not folded.endswith(linesep):
                    raise HeaderWriteError(
                        "folded header does not end with "
                        + repr(linesep)
                        + ": "
                        + repr(folded)
                    )
                if NEWLINE_WITHOUT_FWSP.search(folded.removesuffix(linesep)):
                    raise HeaderWriteError(
                        "folded header contains newline: " + repr(folded)
                    )
            self.write(folded)
        self.write(self._NL)

    #
    # Handlers for writing types and subtypes
    #

    def _handle_text(self, msg):
        """Write a text payload, re-encoding bytes and mangling From_ lines."""
        payload = msg.get_payload()
        if payload is None:
            return
        if not isinstance(payload, str):
            raise TypeError("string payload expected: %s" % type(payload))
        if _has_surrogates(msg._payload):
            charset = msg.get_param("charset")
            if charset is not None:
                # A copy is taken so the original message is not modified.
                msg = deepcopy(msg)
                del msg["content-transfer-encoding"]
                msg.set_payload(msg._payload, charset)
                payload = msg.get_payload()
                self._munge_cte = (
                    msg["content-transfer-encoding"],
                    msg["content-type"],
                )
        if self._mangle_from_:
            payload = fcre.sub(">From ", payload)
        self._write_lines(payload)

    # Default body handler
    _writeBody = _handle_text

    def _handle_multipart(self, msg):
        # Each part is written separately, then joined, so that the boundary
        # can be chosen from text that does not contain it.
        msgtexts = []
        subparts = msg.get_payload()
        if subparts is None:
            subparts = []
        elif isinstance(subparts, str):
            # A non-strict parse of a message with no start boundary.
            self.write(subparts)
            return
        elif not isinstance(subparts, list):
            subparts = [subparts]
        for part in subparts:
            s = self._new_buffer()
            g = self.clone(s)
            g.flatten(part, unixfrom=False, linesep=self._NL)
            msgtexts.append(s.getvalue())
        boundary = msg.get_boundary()
        if not boundary:
            # Choose a boundary that does not appear in any part.
            alltext = self._encoded_NL.join(msgtexts)
            boundary = self._make_boundary(alltext)
            msg.set_boundary(boundary)
        # The preamble, when present, gets a trailing newline.
        if msg.preamble is not None:
            if self._mangle_from_:
                preamble = fcre.sub(">From ", msg.preamble)
            else:
                preamble = msg.preamble
            self._write_lines(preamble)
            self.write(self._NL)
        # dash-boundary transport-padding CRLF
        self.write("--" + boundary + self._NL)
        # body-part
        if msgtexts:
            self._fp.write(msgtexts.pop(0))
        # *encapsulation: delimiter transport-padding CRLF, then body-part
        for body_part in msgtexts:
            self.write(self._NL + "--" + boundary + self._NL)
            self._fp.write(body_part)
        # close-delimiter transport-padding
        self.write(self._NL + "--" + boundary + "--" + self._NL)
        if msg.epilogue is not None:
            if self._mangle_from_:
                epilogue = fcre.sub(">From ", msg.epilogue)
            else:
                epilogue = msg.epilogue
            self._write_lines(epilogue)

    def _handle_multipart_signed(self, msg):
        # RFC 1847 section 2.1 makes the signed contents part of the signature,
        # so header wrapping is turned off to keep them as they were.
        p = self.policy
        self.policy = p.clone(max_line_length=0)
        try:
            self._handle_multipart(msg)
        finally:
            self.policy = p

    def _handle_message_delivery_status(self, msg):
        # Writing the header blocks straight to the file would leave an extra
        # newline between the last block and the boundary.
        blocks = []
        for part in msg.get_payload():
            s = self._new_buffer()
            g = self.clone(s)
            g.flatten(part, unixfrom=False, linesep=self._NL)
            text = s.getvalue()
            lines = text.split(self._encoded_NL)
            # Drop the trailing empty line the flatten left behind.
            if lines and lines[-1] == self._encoded_EMPTY:
                blocks.append(self._encoded_NL.join(lines[:-1]))
            else:
                blocks.append(text)
        # Joining with a newline separates the blocks by one empty line without
        # adding one after the last block.
        self._fp.write(self._encoded_NL.join(blocks))

    def _handle_message(self, msg):
        s = self._new_buffer()
        g = self.clone(s)
        # A message/rfc822 payload is a one element list holding the subpart.
        # A string payload happens when HeaderParser read such a message, and
        # then the string is the body to write.
        payload = msg._payload
        if isinstance(payload, list):
            g.flatten(msg.get_payload(0), unixfrom=False, linesep=self._NL)
            payload = s.getvalue()
        else:
            payload = self._encode(payload)
        self._fp.write(payload)

    @classmethod
    def _make_boundary(cls, text=None):
        """Craft a random boundary that does not appear in text."""
        token = random.randrange(sys.maxsize)
        boundary = ("=" * 15) + (_fmt % token) + "=="
        if text is None:
            return boundary
        b = boundary
        counter = 0
        while True:
            cre = cls._compile_re("^--" + re.escape(b) + "(--)?\r?$", re.MULTILINE)
            if not cre.search(text):
                break
            b = boundary + "." + str(counter)
            counter += 1
        return b

    @classmethod
    def _compile_re(cls, s, flags):
        """Compile the boundary pattern, as text here and as bytes below."""
        return re.compile(s, flags)


class BytesGenerator(Generator):
    """Generates a bytes version of a Message object tree.

    Functionally identical to Generator except that the output is bytes.
    Bytes that came in as surrogate escapes are written back as those bytes.
    With cte_type set to 7bit, non-ASCII bytes are content transfer encoded
    using the unknown-8bit charset instead.  The output file must accept
    bytes.
    """

    def write(self, s):
        """Write a string to the output file as surrogate-escaped bytes."""
        self._fp.write(s.encode("ascii", "surrogateescape"))

    def _new_buffer(self):
        return BytesIO()

    def _encode(self, s):
        return s.encode("ascii")

    def _write_headers(self, msg):
        # The string version with the 8bit handling added.
        for h, v in msg.raw_items():
            folded = self.policy.fold_binary(h, v)
            self._fp.write(folded)
        self.write(self._NL)

    def _handle_text(self, msg):
        # Surrogates mean the source was bytes, so those bytes are written back
        # out unchanged rather than re-encoded.
        if msg._payload is None:
            return
        if _has_surrogates(msg._payload) and not self.policy.cte_type == "7bit":
            if self._mangle_from_:
                msg._payload = fcre.sub(">From ", msg._payload)
            self._write_lines(msg._payload)
        else:
            Generator._handle_text(self, msg)

    # Default body handler
    _writeBody = _handle_text

    @classmethod
    def _compile_re(cls, s, flags):
        return re.compile(s.encode("ascii"), flags)


_FMT = "[Non-text (%(type)s) part of message omitted, filename %(filename)s]"


class DecodedGenerator(Generator):
    """Generates a text representation of a message.

    Like Generator, except that a non-text part is replaced by a format
    string describing it.
    """

    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, fmt=None, *, policy=None):
        """Like Generator.__init__, with an extra fmt.

        Every subpart is walked.  A text part prints its payload, and any
        other part prints fmt, which may use the keywords type, maintype,
        subtype, filename, description and encoding.  The default fmt
        is a note that the part was omitted.
        """
        Generator.__init__(self, outfp, mangle_from_, maxheaderlen, policy=policy)
        if fmt is None:
            self._fmt = _FMT
        else:
            self._fmt = fmt

    def _dispatch(self, msg):
        for part in msg.walk():
            maintype = part.get_content_maintype()
            if maintype == "text":
                print(part.get_payload(decode=False), file=self)
            elif maintype == "multipart":
                # Containers have nothing of their own to print.
                pass
            else:
                print(
                    self._fmt
                    % {
                        "type": part.get_content_type(),
                        "maintype": part.get_content_maintype(),
                        "subtype": part.get_content_subtype(),
                        "filename": part.get_filename("[no filename]"),
                        "description": part.get(
                            "Content-Description", "[no description]"
                        ),
                        "encoding": part.get(
                            "Content-Transfer-Encoding", "[no encoding]"
                        ),
                    },
                    file=self,
                )


# Helper used by Generator._make_boundary
_width = len(repr(sys.maxsize - 1))
_fmt = "%%0%dd" % _width

# Backward compatibility
_make_boundary = Generator._make_boundary
