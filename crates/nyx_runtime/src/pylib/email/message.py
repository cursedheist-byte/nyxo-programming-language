"""Basic message object for the email package object model."""

__all__ = ["Message", "EmailMessage"]

import binascii
import re
import quopri
from io import BytesIO, StringIO

from email import utils
from email import errors
from email._policybase import compat32
from email import charset as _charset
from email._encoded_words import decode_b

Charset = _charset.Charset

SEMISPACE = "; "

# The characters that force a parameter value to be quoted.
tspecials = re.compile(r'[ \(\)<>@,;:\\"/\[\]\?=]')


def _splitparam(param):
    """Split a header into its value and its first parameter.

    The split is on the first semicolon.  When there is none, the second item
    of the result is None.
    """
    a, sep, b = str(param).partition(";")
    if not sep:
        return a.strip(), None
    return a.strip(), b.strip()


def _formatparam(param, value=None, quote=True):
    """Format a key=value pair, quoting or RFC 2231 encoding as needed."""
    if value is not None and len(value) > 0:
        # A tuple is an RFC 2231 value of (charset, language, text), and such
        # a value is never quoted.
        if isinstance(value, tuple):
            param += "*"
            value = utils.encode_rfc2231(value[2], value[0], value[1])
            return "%s=%s" % (param, value)
        try:
            value.encode("ascii")
        except UnicodeEncodeError:
            param += "*"
            value = utils.encode_rfc2231(value, "utf-8", "")
            return "%s=%s" % (param, value)
        if quote or tspecials.search(value):
            return '%s="%s"' % (param, utils.quote(value))
        return "%s=%s" % (param, value)
    return param


def _parseparam(s):
    """Split a parameter string on the semicolons outside quotes."""
    s = ";" + str(s)
    plist = []
    start = 0
    while s.find(";", start) == start:
        start += 1
        end = s.find(";", start)
        ind, diff = start, 0
        while end > 0:
            diff += s.count('"', ind, end) - s.count('\\"', ind, end)
            if diff % 2 == 0:
                break
            end, ind = ind, s.find(";", end + 1)
        if end < 0:
            end = len(s)
        i = s.find("=", start, end)
        if i == -1:
            f = s[start:end]
        else:
            f = s[start:i].rstrip().lower() + "=" + s[i + 1 : end].lstrip()
        plist.append(f.strip())
        start = end
    return plist


def _unquotevalue(value):
    """Strip the quotes from a parameter value, keeping any 3-tuple shape."""
    if isinstance(value, tuple):
        return value[0], value[1], utils.unquote(value[2])
    return utils.unquote(value)


def _decode_uu(encoded):
    """Decode uuencoded data."""
    decoded_lines = []
    encoded_lines_iter = iter(encoded.splitlines())
    for line in encoded_lines_iter:
        if line.startswith(b"begin "):
            mode, _, path = line.removeprefix(b"begin ").partition(b" ")
            try:
                int(mode, base=8)
            except ValueError:
                continue
            break
    else:
        raise ValueError("begin line not found")
    for line in encoded_lines_iter:
        if not line:
            raise ValueError("Truncated input")
        if line.strip(b" \t\r\n\f") == b"end":
            break
        try:
            decoded_line = binascii.a2b_uu(line)
        except binascii.Error:
            # Some encoders count the length byte wrongly, so retry with the
            # number of bytes the length byte itself claims.
            nbytes = (((line[0] - 32) & 63) * 4 + 5) // 3
            decoded_line = binascii.a2b_uu(line[:nbytes])
        decoded_lines.append(decoded_line)

    return b"".join(decoded_lines)


class Message:
    """Basic message object.

    A message is a set of RFC 5322 headers and a payload.  The payload is a
    list of Message objects for a container (multipart or message/rfc822)
    and text otherwise.

    Part of the mapping interface is implemented, on the assumption that a
    header appears once.  Headers that may repeat need the explicit API.
    """

    def __init__(self, policy=compat32):
        self.policy = policy
        self._headers = []
        self._unixfrom = None
        self._payload = None
        self._charset = None
        # Defaults for multipart messages.
        self.preamble = None
        self.epilogue = None
        self.defects = []
        # Default content type.
        self._default_type = "text/plain"

    def __str__(self):
        """Return the entire formatted message as a string."""
        return self.as_string()

    def as_string(self, unixfrom=False, maxheaderlen=0, policy=None):
        """Return the entire formatted message as a string.

        unixfrom includes the Unix From_ envelope header.  maxheaderlen
        defaults to 0 for backwards compatibility.  policy is passed to the
        Generator; without it the policy on this message is used.
        """
        from email.generator import Generator

        policy = self.policy if policy is None else policy
        fp = StringIO()
        g = Generator(fp, mangle_from_=False, maxheaderlen=maxheaderlen, policy=policy)
        g.flatten(self, unixfrom=unixfrom)
        return fp.getvalue()

    def __bytes__(self):
        """Return the entire formatted message as a bytes object."""
        return self.as_bytes()

    def as_bytes(self, unixfrom=False, policy=None):
        """Return the entire formatted message as a bytes object.

        unixfrom includes the Unix From_ envelope header.  policy is passed
        to the BytesGenerator; without it the policy on this message is used.
        """
        from email.generator import BytesGenerator

        policy = self.policy if policy is None else policy
        fp = BytesIO()
        g = BytesGenerator(fp, mangle_from_=False, policy=policy)
        g.flatten(self, unixfrom=unixfrom)
        return fp.getvalue()

    def is_multipart(self):
        """Return True if the message consists of multiple parts."""
        return isinstance(self._payload, list)

    #
    # Unix From_ line
    #
    def set_unixfrom(self, unixfrom):
        """Set the Unix From_ envelope header."""
        self._unixfrom = unixfrom

    def get_unixfrom(self):
        """Return the Unix From_ envelope header, or None."""
        return self._unixfrom

    #
    # Payload manipulation.
    #
    def attach(self, payload):
        """Add payload to the current payload.

        The payload becomes a list of objects, so a scalar payload needs
        set_payload instead.
        """
        if self._payload is None:
            self._payload = [payload]
            return
        if not isinstance(self._payload, list):
            raise TypeError(
                "Attach is not valid on a message with a non-multipart payload"
            )
        self._payload.append(payload)

    def get_payload(self, i=None, decode=False):
        """Return a reference to the payload.

        The payload is a list for a container and a string otherwise.  i
        selects an item from the list.  decode applies the declared
        Content-Transfer-Encoding, which for a container yields None.
        """
        # The lookup table for the combinations of i, decode and multipart is
        # in the package documentation; the branch order below reproduces it.
        if self.is_multipart():
            if decode:
                return None
            if i is None:
                return self._payload
            return self._payload[i]
        if i is not None and not isinstance(self._payload, list):
            raise TypeError("Expected list, got %s" % type(self._payload))
        payload = self._payload
        cte = self.get("content-transfer-encoding", "")
        if hasattr(cte, "cte"):
            cte = cte.cte
        else:
            # cte may be a Header, so stringify it first.
            cte = str(cte).strip().lower()
        if not decode:
            if isinstance(payload, str) and utils._has_surrogates(payload):
                try:
                    bpayload = payload.encode("ascii", "surrogateescape")
                    try:
                        payload = bpayload.decode(
                            self.get_content_charset("ascii"), "replace"
                        )
                    except LookupError:
                        payload = bpayload.decode("ascii", "replace")
                except UnicodeEncodeError:
                    pass
            return payload
        if isinstance(payload, str):
            try:
                bpayload = payload.encode("ascii", "surrogateescape")
            except UnicodeEncodeError:
                # An RFC compliant message is all ASCII, but a string that is
                # not still has to become some bytes without failing.
                bpayload = payload.encode("raw-unicode-escape")
        else:
            bpayload = payload
        if cte == "quoted-printable":
            return quopri.decodestring(bpayload)
        if cte == "base64":
            value, defects = decode_b(b"".join(bpayload.splitlines()))
            for defect in defects:
                self.policy.handle_defect(self, defect)
            return value
        if cte in ("x-uuencode", "uuencode", "uue", "x-uue"):
            try:
                return _decode_uu(bpayload)
            except ValueError:
                return bpayload
        if isinstance(payload, str):
            return bpayload
        return payload

    def set_payload(self, payload, charset=None):
        """Set the payload to the given value.

        charset sets the message's default character set; see
        set_charset for the details.
        """
        if hasattr(payload, "encode"):
            if charset is None:
                self._payload = payload
                return
            if not isinstance(charset, Charset):
                charset = Charset(charset)
            payload = payload.encode(charset.output_charset, "surrogateescape")
        if hasattr(payload, "decode"):
            self._payload = payload.decode("ascii", "surrogateescape")
        else:
            self._payload = payload
        if charset is not None:
            self.set_charset(charset)

    def set_charset(self, charset):
        """Set the charset of the payload.

        charset is a Charset, a charset name, or None.  None removes the
        charset parameter from the Content-Type header.  The MIME headers are
        added as needed, and the payload is body-encoded when the declared
        input charset differs from the output charset.
        """
        if charset is None:
            self.del_param("charset")
            self._charset = None
            return
        if not isinstance(charset, Charset):
            charset = Charset(charset)
        self._charset = charset
        if "MIME-Version" not in self:
            self.add_header("MIME-Version", "1.0")
        if "Content-Type" not in self:
            self.add_header(
                "Content-Type", "text/plain", charset=charset.get_output_charset()
            )
        else:
            self.set_param("charset", charset.get_output_charset())
        if charset != charset.get_output_charset():
            self._payload = charset.body_encode(self._payload)
        if "Content-Transfer-Encoding" not in self:
            cte = charset.get_body_encoding()
            try:
                cte(self)
            except TypeError:
                # Allow text through even though it will not survive
                # serialisation, which is what the original code did.
                payload = self._payload
                if payload:
                    try:
                        payload = payload.encode("ascii", "surrogateescape")
                    except UnicodeError:
                        payload = payload.encode(charset.output_charset)
                self._payload = charset.body_encode(payload)
                self.add_header("Content-Transfer-Encoding", cte)

    def get_charset(self):
        """Return the Charset instance associated with the payload."""
        return self._charset

    #
    # MAPPING INTERFACE (partial)
    #
    def __len__(self):
        """Return the total number of headers, including duplicates."""
        return len(self._headers)

    def __getitem__(self, name):
        """Get a header value, or None when the header is missing.

        If the header appeared more than once, which occurrence is returned is
        undefined; use get_all for those.
        """
        return self.get(name)

    def __setitem__(self, name, val):
        """Set the value of a header.

        This appends rather than replacing, so del msg[name] comes first to
        overwrite an existing header.
        """
        max_count = self.policy.header_max_count(name)
        if max_count:
            lname = name.lower()
            found = 0
            for k, v in self._headers:
                if k.lower() == lname:
                    found += 1
                    if found >= max_count:
                        raise ValueError(
                            "There may be at most {} {} headers in a message".format(
                                max_count, name
                            )
                        )
        self._headers.append(self.policy.header_store_parse(name, val))

    def __delitem__(self, name):
        """Delete all occurrences of a header, if present.

        A missing header is not an error.
        """
        name = name.lower()
        newheaders = []
        for k, v in self._headers:
            if k.lower() != name:
                newheaders.append((k, v))
        self._headers = newheaders

    def __contains__(self, name):
        name_lower = name.lower()
        for k, v in self._headers:
            if name_lower == k.lower():
                return True
        return False

    def __iter__(self):
        for field, value in self._headers:
            yield field

    def keys(self):
        """Return a list of all the message's header field names.

        The order is the order the headers appeared in the original message or
        were added, and duplicates are kept.  A deleted and re-added field is
        always last.
        """
        return [k for k, v in self._headers]

    def values(self):
        """Return a list of all the message's header values, in order."""
        return [self.policy.header_fetch_parse(k, v) for k, v in self._headers]

    def items(self):
        """Return all the message's (name, value) header pairs, in order."""
        return [(k, self.policy.header_fetch_parse(k, v)) for k, v in self._headers]

    def get(self, name, failobj=None):
        """Get a header value, returning failobj when it is missing."""
        name = name.lower()
        for k, v in self._headers:
            if k.lower() == name:
                return self.policy.header_fetch_parse(k, v)
        return failobj

    #
    # "Internal" methods: public API, but meant for a parser or a generator
    # rather than for application code.
    #

    def set_raw(self, name, value):
        """Store a name and value in the model without modification.

        This is an "internal" API, intended only for a parser.
        """
        self._headers.append((name, value))

    def raw_items(self):
        """Return the (name, value) header pairs without modification.

        This is an "internal" API, intended only for a generator.
        """
        return iter(self._headers.copy())

    #
    # Additional useful stuff
    #

    def get_all(self, name, failobj=None):
        """Return a list of all the values for the named field, in order.

        A deleted and re-added field is always last.  failobj is returned
        when no such field exists.
        """
        values = []
        name = name.lower()
        for k, v in self._headers:
            if k.lower() == name:
                values.append(self.policy.header_fetch_parse(k, v))
        if not values:
            return failobj
        return values

    def add_header(self, _name, _value, **_params):
        """Extended header setting.

        _name is the header field to add.  Each keyword argument sets an
        additional parameter, with underscores turned into dashes.  A value of
        None adds only the bare key.  A 3-tuple value of (charset, language,
        text) is encoded per RFC 2231; any other non-ASCII value is encoded as
        UTF-8 with an empty language.
        """
        parts = []
        for k, v in _params.items():
            if v is None:
                parts.append(k.replace("_", "-"))
            else:
                parts.append(_formatparam(k.replace("_", "-"), v))
        if _value is not None:
            parts.insert(0, _value)
        self[_name] = SEMISPACE.join(parts)

    def replace_header(self, _name, _value):
        """Replace the first matching header, keeping order and case.

        A KeyError is raised when no header matched.
        """
        _name = _name.lower()
        for i, (k, v) in zip(range(len(self._headers)), self._headers):
            if k.lower() == _name:
                self._headers[i] = self.policy.header_store_parse(k, _value)
                break
        else:
            raise KeyError(_name)

    #
    # Use these three methods instead of the three above.
    #

    def get_content_type(self):
        """Return the message's content type, as a lower case main/sub.

        A missing Content-Type header gives the default type, and a type
        without exactly one slash is reported as text/plain, which is what
        RFC 2045 section 5.2 requires.
        """
        missing = object()
        value = self.get("content-type", missing)
        if value is missing:
            return self.get_default_type()
        ctype = _splitparam(value)[0].lower()
        if ctype.count("/") != 1:
            return "text/plain"
        return ctype

    def get_content_maintype(self):
        """Return the main type of get_content_type."""
        return self.get_content_type().split("/")[0]

    def get_content_subtype(self):
        """Return the subtype of get_content_type."""
        return self.get_content_type().split("/")[1]

    def get_default_type(self):
        """Return the default content type.

        This is text/plain unless the message is a subpart of a
        multipart/digest container, where it is message/rfc822.
        """
        return self._default_type

    def set_default_type(self, ctype):
        """Set the default content type, which no header stores."""
        self._default_type = ctype

    def _get_params_preserve(self, failobj, header):
        """Like get_params, but keep the quoting of the values."""
        missing = object()
        value = self.get(header, missing)
        if value is missing:
            return failobj
        params = []
        for p in _parseparam(value):
            try:
                name, val = p.split("=", 1)
                name = name.strip()
                val = val.strip()
            except ValueError:
                # A bare attribute carries no value.
                name = p.strip()
                val = ""
            params.append((name, val))
        params = utils.decode_params(params)
        return params

    def get_params(self, failobj=None, header="content-type", unquote=True):
        """Return the message's header parameters as a list of pairs.

        The pairs are split on the =, and a parameter without one has the
        empty string as its value.  failobj is returned when header is
        missing, and unquote controls whether the values are unquoted.
        """
        missing = object()
        params = self._get_params_preserve(missing, header)
        if params is missing:
            return failobj
        if unquote:
            return [(k, _unquotevalue(v)) for k, v in params]
        return params

    def get_param(self, param, failobj=None, header="content-type", unquote=True):
        """Return a parameter value from header, or failobj.

        Parameter names are compared case insensitively.  The value is a
        string, or a 3-tuple of (charset, language, value) when it was RFC 2231
        encoded.  Either charset or language can be None, in which case the
        value is US-ASCII.  The value is unquoted unless unquote is False.
        """
        if header not in self:
            return failobj
        for k, v in self._get_params_preserve(failobj, header):
            if k.lower() == param.lower():
                if unquote:
                    return _unquotevalue(v)
                return v
        return failobj

    def set_param(
        self,
        param,
        value,
        header="Content-Type",
        requote=True,
        charset=None,
        language="",
        replace=False,
    ):
        """Set a parameter in the Content-Type header.

        An existing parameter is replaced.  A missing Content-Type header is
        created as text/plain with the parameter appended.  charset makes
        the value RFC 2231 encoded with language.  requote controls quoting
        and replace keeps the header's position instead of deleting it first.
        """
        if not isinstance(value, tuple) and charset:
            value = (charset, language, value)

        if header not in self and header.lower() == "content-type":
            ctype = "text/plain"
        else:
            ctype = self.get(header)
        if not self.get_param(param, header=header):
            if not ctype:
                ctype = _formatparam(param, value, requote)
            else:
                ctype = SEMISPACE.join([ctype, _formatparam(param, value, requote)])
        else:
            ctype = ""
            for old_param, old_value in self.get_params(header=header, unquote=requote):
                append_param = ""
                if old_param.lower() == param.lower():
                    append_param = _formatparam(param, value, requote)
                else:
                    append_param = _formatparam(old_param, old_value, requote)
                if not ctype:
                    ctype = append_param
                else:
                    ctype = SEMISPACE.join([ctype, append_param])
        if ctype != self.get(header):
            if replace:
                self.replace_header(header, ctype)
            else:
                del self[header]
                self[header] = ctype

    def del_param(self, param, header="content-type", requote=True):
        """Remove a parameter from header, rewriting the header without it.

        All remaining values are quoted as needed unless requote is False.  A
        missing header is not an error.
        """
        if header not in self:
            return
        new_ctype = ""
        for p, v in self.get_params(header=header, unquote=requote):
            if p.lower() != param.lower():
                if not new_ctype:
                    new_ctype = _formatparam(p, v, requote)
                else:
                    new_ctype = SEMISPACE.join([new_ctype, _formatparam(p, v, requote)])
        if new_ctype != self.get(header):
            del self[header]
            self[header] = new_ctype

    def set_type(self, type, header="Content-Type", requote=True):
        """Set the maintype/subtype of header, keeping its parameters.

        type must contain exactly one slash.  Setting Content-Type also adds
        a MIME-Version header.  Unless requote is False, the parameters are
        quoted.
        """
        if not type.count("/") == 1:
            raise ValueError
        if header.lower() == "content-type":
            del self["mime-version"]
            self["MIME-Version"] = "1.0"
        if header not in self:
            self[header] = type
            return
        params = self.get_params(header=header, unquote=requote)
        del self[header]
        self[header] = type
        # The first param is the old type itself.
        for p, v in params[1:]:
            self.set_param(p, v, header, requote)

    def get_filename(self, failobj=None):
        """Return the unquoted filename of the payload, if any.

        The filename comes from the Content-Disposition filename parameter,
        falling back to the Content-Type name parameter.
        """
        missing = object()
        filename = self.get_param("filename", missing, "content-disposition")
        if filename is missing:
            filename = self.get_param("name", missing, "content-type")
        if filename is missing:
            return failobj
        return utils.collapse_rfc2231_value(filename).strip()

    def get_boundary(self, failobj=None):
        """Return the unquoted, right-stripped multipart boundary, if any.

        RFC 2046 allows a boundary to start with whitespace but not to end with
        it, hence the strip.
        """
        missing = object()
        boundary = self.get_param("boundary", missing)
        if boundary is missing:
            return failobj
        return utils.collapse_rfc2231_value(boundary).rstrip()

    def set_boundary(self, boundary):
        """Set the boundary parameter of Content-Type.

        Unlike deleting and re-adding the header, this keeps the header in
        place.  HeaderParseError is raised when there is no Content-Type
        header to change.
        """
        missing = object()
        params = self._get_params_preserve(missing, "content-type")
        if params is missing:
            raise errors.HeaderParseError("No Content-Type header found")
        newparams = []
        foundp = False
        for pk, pv in params:
            if pk.lower() == "boundary":
                newparams.append(("boundary", '"%s"' % boundary))
                foundp = True
            else:
                newparams.append((pk, pv))
        if not foundp:
            # The original header had no boundary, so append one.
            newparams.append(("boundary", '"%s"' % boundary))
        newheaders = []
        for h, v in self._headers:
            if h.lower() == "content-type":
                parts = []
                for k, v in newparams:
                    if v == "":
                        parts.append(k)
                    else:
                        parts.append("%s=%s" % (k, v))
                val = SEMISPACE.join(parts)
                newheaders.append(self.policy.header_store_parse(h, val))
            else:
                newheaders.append((h, v))
        self._headers = newheaders

    def get_content_charset(self, failobj=None):
        """Return the lower cased charset parameter of Content-Type.

        An RFC 2231 encoded value is decoded first.  failobj is returned when
        there is no Content-Type header, no charset parameter, or a charset
        that is not US-ASCII.
        """
        missing = object()
        charset = self.get_param("charset", missing)
        if charset is missing:
            return failobj
        if isinstance(charset, tuple):
            pcharset = charset[0] or "us-ascii"
            try:
                as_bytes = charset[2].encode("raw-unicode-escape")
                charset = str(as_bytes, pcharset)
            except (LookupError, UnicodeError):
                charset = charset[2]
        try:
            charset.encode("us-ascii")
        except UnicodeError:
            return failobj
        # RFC 2046 section 4.1.2 makes charsets case insensitive.
        return charset.lower()

    def get_charsets(self, failobj=None):
        """Return the charset of this message and of every subpart.

        Each item is the charset parameter of that part, or failobj.  The
        list has one entry per part plus one for this message, so a
        non-multipart message gives a list of length one.
        """
        return [part.get_content_charset(failobj) for part in self.walk()]

    def get_content_disposition(self):
        """Return the content disposition, or None.

        The value is inline, attachment or None, as RFC 2183 defines.
        """
        value = self.get("content-disposition")
        if value is None:
            return None
        c_d = _splitparam(value)[0].lower()
        return c_d

    # I.e. def walk(self): ...
    from email.iterators import walk


class MIMEPart(Message):
    def __init__(self, policy=None):
        if policy is None:
            from email.policy import default

            policy = default
        super().__init__(policy)

    def as_string(self, unixfrom=False, maxheaderlen=None, policy=None):
        """Return the entire formatted message as a string.

        unixfrom includes the Unix From_ envelope header.  maxheaderlen
        exists for compatibility with Message but defaults to None, which
        takes the header length limit from the policy.  policy is passed to
        the Generator.
        """
        policy = self.policy if policy is None else policy
        if maxheaderlen is None:
            maxheaderlen = policy.max_line_length
        return super().as_string(unixfrom, maxheaderlen, policy)

    def __str__(self):
        return self.as_string(policy=self.policy.clone(utf8=True))

    def is_attachment(self):
        """Return True when Content-Disposition says attachment."""
        c_d = self.get("content-disposition")
        return False if c_d is None else c_d.content_disposition == "attachment"

    def _find_body(self, part, preferencelist):
        if part.is_attachment():
            return
        maintype, subtype = part.get_content_type().split("/")
        if maintype == "text":
            if subtype in preferencelist:
                yield (preferencelist.index(subtype), part)
            return
        if maintype != "multipart" or not self.is_multipart():
            return
        if subtype != "related":
            for subpart in part.iter_parts():
                yield from self._find_body(subpart, preferencelist)
            return
        if "related" in preferencelist:
            yield (preferencelist.index("related"), part)
        candidate = None
        start = part.get_param("start")
        if start:
            for subpart in part.iter_parts():
                if subpart["content-id"] == start:
                    candidate = subpart
                    break
        if candidate is None:
            subparts = part.get_payload()
            if subparts:
                candidate = subparts[0]
            else:
                candidate = None
        if candidate is not None:
            yield from self._find_body(candidate, preferencelist)

    def get_body(self, preferencelist=("related", "html", "plain")):
        """Return the best candidate part to display as the body.

        The search is depth first from this part, taking the first part that
        matches each item of preferencelist in turn.  When related is not in
        the list, the root part of a multipart/related is itself a candidate.
        Parts marked as attachments are ignored.
        """
        best_prio = len(preferencelist)
        body = None
        for prio, part in self._find_body(self, preferencelist):
            if prio < best_prio:
                best_prio = prio
                body = part
                if prio == 0:
                    break
        return body

    _body_types = {
        ("text", "plain"),
        ("text", "html"),
        ("multipart", "related"),
        ("multipart", "alternative"),
    }

    def iter_attachments(self):
        """Iterate over the non-body parts of a multipart.

        The first of each of text/plain, text/html, multipart/related and
        multipart/alternative in the multipart is skipped unless it is marked
        as an attachment, and the rest are yielded.  For multipart/related
        everything except the root part is yielded, and nothing is yielded for
        multipart/alternative or a non-multipart.
        """
        maintype, subtype = self.get_content_type().split("/")
        if maintype != "multipart" or subtype == "alternative":
            return
        payload = self.get_payload()
        # A malformed message can claim to be multipart and still have a single
        # text body, which would make copy() fail.
        try:
            parts = payload.copy()
        except AttributeError:
            return

        if maintype == "multipart" and subtype == "related":
            # For related, everything but the root is an attachment.  The root
            # is named by start, and without it the first part is the root.
            start = self.get_param("start")
            if start:
                found = False
                attachments = []
                for part in parts:
                    if part.get("content-id") == start:
                        found = True
                    else:
                        attachments.append(part)
                if found:
                    yield from attachments
                    return
            parts.pop(0)
            yield from parts
            return
        # Otherwise this inverts the get_body logic; for odd cases such as
        # non-text related parts it only works when the sender set
        # Content-Disposition.
        seen = []  # Only the first of each candidate type is skipped.
        for part in parts:
            maintype, subtype = part.get_content_type().split("/")
            if (
                (maintype, subtype) in self._body_types
                and not part.is_attachment()
                and subtype not in seen
            ):
                seen.append(subtype)
                continue
            yield part

    def iter_parts(self):
        """Iterate over the immediate subparts of a multipart, or nothing."""
        if self.is_multipart():
            yield from self.get_payload()

    def get_content(self, *args, content_manager=None, **kw):
        """Return the content of this part, as decoded by a content manager."""
        if content_manager is None:
            content_manager = self.policy.content_manager
        return content_manager.get_content(self, *args, **kw)

    def set_content(self, *args, content_manager=None, **kw):
        """Set the content of this part through a content manager."""
        if content_manager is None:
            content_manager = self.policy.content_manager
        content_manager.set_content(self, *args, **kw)

    def _make_multipart(self, subtype, disallowed_subtypes, boundary):
        if self.get_content_maintype() == "multipart":
            existing_subtype = self.get_content_subtype()
            disallowed_subtypes = disallowed_subtypes + (subtype,)
            if existing_subtype in disallowed_subtypes:
                raise ValueError(
                    "Cannot convert {} to {}".format(existing_subtype, subtype)
                )
        keep_headers = []
        part_headers = []
        for name, value in self._headers:
            if name.lower().startswith("content-"):
                part_headers.append((name, value))
            else:
                keep_headers.append((name, value))
        if part_headers:
            # Existing content moves into the first subpart.
            part = type(self)(policy=self.policy)
            part._headers = part_headers
            part._payload = self._payload
            self._payload = [part]
        else:
            self._payload = []
        self._headers = keep_headers
        self["Content-Type"] = "multipart/" + subtype
        if boundary is not None:
            self.set_param("boundary", boundary)

    def make_related(self, boundary=None):
        """Turn this part into a multipart/related container."""
        self._make_multipart("related", ("alternative", "mixed"), boundary)

    def make_alternative(self, boundary=None):
        """Turn this part into a multipart/alternative container."""
        self._make_multipart("alternative", ("mixed",), boundary)

    def make_mixed(self, boundary=None):
        """Turn this part into a multipart/mixed container."""
        self._make_multipart("mixed", (), boundary)

    def _add_multipart(self, _subtype, *args, _disp=None, **kw):
        if (
            self.get_content_maintype() != "multipart"
            or self.get_content_subtype() != _subtype
        ):
            getattr(self, "make_" + _subtype)()
        part = type(self)(policy=self.policy)
        part.set_content(*args, **kw)
        if _disp and "content-disposition" not in part:
            part["Content-Disposition"] = _disp
        self.attach(part)

    def add_related(self, *args, **kw):
        """Add a subpart, making this a multipart/related when it is not."""
        self._add_multipart("related", *args, _disp="inline", **kw)

    def add_alternative(self, *args, **kw):
        """Add a subpart, making this a multipart/alternative when it is not."""
        self._add_multipart("alternative", *args, **kw)

    def add_attachment(self, *args, **kw):
        """Add an attachment, making this a multipart/mixed when it is not."""
        self._add_multipart("mixed", *args, _disp="attachment", **kw)

    def clear(self):
        """Remove all headers and the payload."""
        self._headers = []
        self._payload = None

    def clear_content(self):
        """Remove the payload and every Content-* header, keeping the rest."""
        self._headers = [
            (n, v) for n, v in self._headers if not n.lower().startswith("content-")
        ]
        self._payload = None


class EmailMessage(MIMEPart):
    def set_content(self, *args, **kw):
        """Set the content and add a MIME-Version header when it is missing."""
        super().set_content(*args, **kw)
        if "MIME-Version" not in self:
            self["MIME-Version"] = "1.0"
