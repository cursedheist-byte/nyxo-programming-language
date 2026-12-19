"""Miscellaneous utilities."""

__all__ = [
    "collapse_rfc2231_value",
    "decode_params",
    "decode_rfc2231",
    "encode_rfc2231",
    "formataddr",
    "formatdate",
    "format_datetime",
    "getaddresses",
    "make_msgid",
    "mktime_tz",
    "parseaddr",
    "parsedate",
    "parsedate_tz",
    "parsedate_to_datetime",
    "unquote",
]

import datetime
import os
import random
import re
import time
import urllib.parse

SPACE = " "
EMPTYSTRING = ""
COMMASPACE = ", "
CRLF = "\r\n"
TICK = "'"

_monthnames = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul",
    "aug", "sep", "oct", "nov", "dec",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]

_daynames = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# RFC 822's military zones are wrong per RFC 1123, so only Z is honoured and
# every other named zone is the one the North American users of the header
# actually meant. The values are HHMM, not seconds, which is why the
# conversion below divides by 100.
_timezones = {
    "UT": 0, "UTC": 0, "GMT": 0, "Z": 0,
    "AST": -400, "ADT": -300,
    "EST": -500, "EDT": -400,
    "CST": -600, "CDT": -500,
    "MST": -700, "MDT": -600,
    "PST": -800, "PDT": -700,
}

specialsre = re.compile(r'[][\\()<>@,:;".]')
escapesre = re.compile(r'[\\"]')


def _parsedate_tz(data):
    """Convert a date to a list whose last element is the zone offset.

    The offset is in seconds, and is None for a -0000 zone, which claims the
    timestamp is UTC without knowing which zone it came from.
    """
    if not data:
        return None
    data = data.split()
    if not data:
        return None
    # The space after the day-of-week comma is optional, so a bare
    # Mon, has to be recognised before the month name is looked at.
    if data[0].endswith(",") or data[0].lower() in _daynames:
        del data[0]
    else:
        i = data[0].rfind(",")
        if i >= 0:
            data[0] = data[0][i + 1:]
    if len(data) == 3:
        # RFC 850 date, deprecated: 1-Jan-95 12:00:00 GMT.
        stuff = data[0].split("-")
        if len(stuff) == 3:
            data = stuff + data[1:]
    if len(data) == 4:
        s = data[3]
        i = s.find("+")
        if i == -1:
            i = s.find("-")
        if i > 0:
            data[3:] = [s[:i], s[i:]]
        else:
            data.append("")
    if len(data) < 5:
        return None
    data = data[:5]
    dd, mm, yy, tm, tz = data
    if not (dd and mm and yy):
        return None
    mm = mm.lower()
    if mm not in _monthnames:
        # Some MUAs put the month first, so try the other order before giving
        # up on the field.
        dd, mm = mm, dd.lower()
        if mm not in _monthnames:
            return None
    mm = _monthnames.index(mm) + 1
    if mm > 12:
        mm -= 12
    if dd[-1] == ",":
        dd = dd[:-1]
    i = yy.find(":")
    if i > 0:
        yy, tm = tm, yy
    if yy[-1] == ",":
        yy = yy[:-1]
        if not yy:
            return None
    if not yy[0].isdigit():
        yy, tz = tz, yy
    if tm[-1] == ",":
        tm = tm[:-1]
    tm = tm.split(":")
    tss = "0"
    if len(tm) == 2:
        thh = tm[0]
        tmm = tm[1]
    elif len(tm) == 3:
        thh = tm[0]
        tmm = tm[1]
        tss = tm[2]
    elif len(tm) == 1 and "." in tm[0]:
        # A few non-compliant MUAs use a full stop between time elements.
        tm = tm[0].split(".")
        if len(tm) == 2:
            thh = tm[0]
            tmm = tm[1]
            tss = 0
        elif len(tm) == 3:
            thh = tm[0]
            tmm = tm[1]
            tss = tm[2]
        else:
            return None
    else:
        return None
    try:
        yy = int(yy)
        dd = int(dd)
        thh = int(thh)
        tmm = int(tmm)
        tss = int(tss)
    except ValueError:
        return None
    if yy < 100:
        # The POSIX rule: 69 to 99 are the twentieth century, everything
        # below is the twenty-first.
        if yy > 68:
            yy += 1900
        else:
            yy += 2000
    tzoffset = None
    tz = tz.upper()
    if tz in _timezones:
        tzoffset = _timezones[tz]
    else:
        try:
            tzoffset = int(tz)
        except ValueError:
            tzoffset = None
        if tzoffset == 0 and tz.startswith("-"):
            # -0000 disclaims knowledge of the zone rather than naming UTC.
            tzoffset = None
    if tzoffset:
        if tzoffset < 0:
            tzsign = -1
            tzoffset = -tzoffset
        else:
            tzsign = 1
        tzoffset = tzsign * ((tzoffset // 100) * 3600 + (tzoffset % 100) * 60)
    # The daylight-saving flag is -1 because the header never says.
    return [yy, mm, dd, thh, tmm, tss, 0, 1, -1, tzoffset]


def parsedate_tz(data):
    """Convert a date string to a time tuple.

    Accounts for military timezones.
    """
    res = _parsedate_tz(data)
    if not res:
        return None
    if res[9] is None:
        res[9] = 0
    return tuple(res)


def parsedate(data):
    """Convert a time string to a time tuple."""
    t = parsedate_tz(data)
    if isinstance(t, tuple):
        return t[:9]
    return t


def mktime_tz(data):
    """Turn a 10-tuple as returned by parsedate_tz() into a POSIX timestamp."""
    if data[9] is None:
        # No zone is known, so the local clock is a better guess than UTC.
        return time.mktime(tuple(data[:8]) + (-1,))
    return _timegm(data) - data[9]


def _timegm(t):
    """Seconds since the epoch for a UTC broken-down time.

    Equals calendar.timegm, which is not importable here, and is written out
    so the mail package does not depend on the calendar module.
    """
    (year, month, day, hour, minute, second) = t[:6]
    # Days from the civil epoch, using the shifted-year trick that makes the
    # month lengths a fixed table.
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    mp = (month + 9) % 12
    doy = (153 * mp + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    return days * 86400 + hour * 3600 + minute * 60 + second


def quote(str):
    """Prepare a string to be used inside a quoted string.

    Only a backslash and a double quote need quoting, and the surrounding
    quotes are the caller's job.
    """
    return str.replace("\\", "\\\\").replace('"', '\\"')


def unquote(str):
    """Remove the quotes from a string."""
    if len(str) > 1:
        if str.startswith('"') and str.endswith('"'):
            return str[1:-1].replace("\\\\", "\\").replace('\\"', '"')
        if str.startswith("<") and str.endswith(">"):
            return str[1:-1]
    return str


# ---------------------------------------------------------------------------
# Address parsing
# ---------------------------------------------------------------------------


class AddrlistClass:
    """Address parser class by Ben Escoto.

    This class interface is deprecated and may be removed in the future; use
    email.utils.AddressList instead.
    """

    def __init__(self, field):
        self.specials = '()<>@,:;."[]'
        self.pos = 0
        self.LWS = " \t"
        self.CR = "\r\n"
        self.FWS = self.LWS + self.CR
        self.atomends = self.specials + self.LWS + self.CR
        # RFC 5322 keeps the period legal inside an obsolete phrase, so a
        # display name like John Q. Public has to parse.
        self.phraseends = self.atomends.replace(".", "")
        self.field = field
        self.commentlist = []

    def gotonext(self):
        """Skip white space and extract comments."""
        wslist = []
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.LWS + "\n\r":
                # A folded header's newline is not part of the phrase, but a
                # space or tab is.
                if c not in "\n\r":
                    wslist.append(c)
                self.pos += 1
            elif c == "(":
                self.commentlist.append(self.getcomment())
            else:
                break
        return EMPTYSTRING.join(wslist)

    def getaddrlist(self):
        """Parse all addresses."""
        result = []
        while self.pos < len(self.field):
            ad = self.getaddress()
            if ad:
                result += ad
            else:
                result.append(("", ""))
        return result

    def getaddress(self):
        """Parse the next address."""
        self.commentlist = []
        self.gotonext()

        oldpos = self.pos
        oldcl = self.commentlist
        plist = self.getphraselist()

        self.gotonext()
        returnlist = []

        if self.pos >= len(self.field):
            # Technically a bad address, since it has no domain.
            if plist:
                returnlist = [(SPACE.join(self.commentlist), plist[0])]
        elif self.field[self.pos] in ".@":
            # The address is a bare addr-spec, so start over and parse it as
            # one.
            self.pos = oldpos
            self.commentlist = oldcl
            addrspec = self.getaddrspec()
            returnlist = [(SPACE.join(self.commentlist), addrspec)]
        elif self.field[self.pos] == ":":
            # A group: everything up to the semicolon is addresses.
            returnlist = []
            fieldlen = len(self.field)
            self.pos += 1
            while self.pos < len(self.field):
                self.gotonext()
                if self.pos < fieldlen and self.field[self.pos] == ";":
                    self.pos += 1
                    break
                returnlist = returnlist + self.getaddress()
        elif self.field[self.pos] == "<":
            # A phrase followed by a route address.
            routeaddr = self.getrouteaddr()
            if self.commentlist:
                returnlist = [
                    (
                        SPACE.join(plist) + " (" + " ".join(self.commentlist) + ")",
                        routeaddr,
                    )
                ]
            else:
                returnlist = [(SPACE.join(plist), routeaddr)]
        else:
            if plist:
                returnlist = [(SPACE.join(self.commentlist), plist[0])]
            elif self.field[self.pos] in self.specials:
                self.pos += 1

        self.gotonext()
        if self.pos < len(self.field) and self.field[self.pos] == ",":
            self.pos += 1
        return returnlist

    def getrouteaddr(self):
        """Parse a route address, which is a Return-path value.

        All the route information is skipped and only the addr-spec is
        returned.
        """
        if self.field[self.pos] != "<":
            return None

        expectroute = False
        self.pos += 1
        self.gotonext()
        adlist = ""
        while self.pos < len(self.field):
            if expectroute:
                self.getdomain()
                expectroute = False
            elif self.field[self.pos] == ">":
                self.pos += 1
                break
            elif self.field[self.pos] == "@":
                self.pos += 1
                expectroute = True
            elif self.field[self.pos] == ":":
                self.pos += 1
            else:
                adlist = self.getaddrspec()
                self.pos += 1
                break
            self.gotonext()
        return adlist

    def getaddrspec(self):
        """Parse an RFC 2822 addr-spec."""
        aslist = []

        self.gotonext()
        while self.pos < len(self.field):
            preserve_ws = True
            c = self.field[self.pos]
            if c == ".":
                if aslist and not aslist[-1].strip():
                    aslist.pop()
                aslist.append(".")
                self.pos += 1
                preserve_ws = False
            elif c == '"':
                aslist.append('"%s"' % quote(self.getquote()))
            elif c in self.atomends:
                if aslist and not aslist[-1].strip():
                    aslist.pop()
                break
            else:
                aslist.append(self.getatom())
            ws = self.gotonext()
            if preserve_ws and ws:
                aslist.append(ws)

        if self.pos >= len(self.field) or self.field[self.pos] != "@":
            return EMPTYSTRING.join(aslist)

        aslist.append("@")
        self.pos += 1
        self.gotonext()
        domain = self.getdomain()
        if not domain:
            # An invalid domain yields no address at all rather than a bare
            # local part, which would look like a successful parse.
            return EMPTYSTRING
        return EMPTYSTRING.join(aslist) + domain

    def getdomain(self):
        """Get the complete domain name from an address."""
        sdlist = []
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.LWS:
                self.pos += 1
            elif c == "(":
                self.commentlist.append(self.getcomment())
            elif c == "[":
                sdlist.append(self.getdomainliteral())
            elif c == ".":
                self.pos += 1
                sdlist.append(".")
            elif c == "@":
                # Two at signs mean a forged or broken address, so refuse to
                # guess which one is the real separator.
                return EMPTYSTRING
            elif c in self.atomends:
                break
            else:
                sdlist.append(self.getatom())
        return EMPTYSTRING.join(sdlist)

    def getdelimited(self, beginchar, endchars, allowcomments=True):
        """Parse a header fragment delimited by special characters.

        beginchar starts the fragment and parsing stops at one of
        endchars. When the current position is not looking at beginchar
        the empty string is returned.
        """
        if self.field[self.pos] != beginchar:
            return ""

        slist = [""]
        quote = False
        self.pos += 1
        while self.pos < len(self.field):
            c = self.field[self.pos]
            if quote:
                slist.append(c)
                quote = False
            elif c in endchars:
                self.pos += 1
                break
            elif allowcomments and c == "(":
                slist.append(self.getcomment())
                # getcomment already advanced the position.
                continue
            elif c == "\\":
                quote = True
            else:
                slist.append(c)
            self.pos += 1

        return EMPTYSTRING.join(slist)

    def getquote(self):
        """Get a quote-delimited fragment from the field."""
        return self.getdelimited('"', '"\r', False)

    def getcomment(self):
        """Get a parenthesis-delimited fragment from the field."""
        return self.getdelimited("(", ")\r", True)

    def getdomainliteral(self):
        """Parse an RFC 2822 domain-literal."""
        return "[%s]" % self.getdelimited("[", "]\r", False)

    def getatom(self, atomends=None):
        """Parse an RFC 2822 atom.

        atomends overrides the default set of end tokens, which is needed by
        getphraselist because a phrase may contain a period.
        """
        atomlist = [""]
        if atomends is None:
            atomends = self.atomends

        while self.pos < len(self.field):
            if self.field[self.pos] in atomends:
                break
            atomlist.append(self.field[self.pos])
            self.pos += 1

        return EMPTYSTRING.join(atomlist)

    def getphraselist(self):
        """Parse a sequence of RFC 2822 phrases.

        A phrase is a run of atoms and quoted strings, and every run of
        whitespace inside one collapses to a single space.
        """
        plist = []

        while self.pos < len(self.field):
            c = self.field[self.pos]
            if c in self.FWS:
                self.pos += 1
            elif c == '"':
                plist.append(self.getquote())
            elif c == "(":
                self.commentlist.append(self.getcomment())
            elif c in self.phraseends:
                break
            else:
                plist.append(self.getatom(self.phraseends))

        return plist


class AddressList(AddrlistClass):
    """An AddressList encapsulates a list of parsed RFC 2822 addresses."""

    def __init__(self, field):
        AddrlistClass.__init__(self, field)
        if field:
            self.addresslist = self.getaddrlist()
        else:
            self.addresslist = []

    def __len__(self):
        return len(self.addresslist)

    def __add__(self, other):
        newaddr = AddressList(None)
        newaddr.addresslist = self.addresslist[:]
        for x in other.addresslist:
            if x not in self.addresslist:
                newaddr.addresslist.append(x)
        return newaddr

    def __iadd__(self, other):
        for x in other.addresslist:
            if x not in self.addresslist:
                self.addresslist.append(x)
        return self

    def __sub__(self, other):
        newaddr = AddressList(None)
        for x in self.addresslist:
            if x not in other.addresslist:
                newaddr.addresslist.append(x)
        return newaddr

    def __isub__(self, other):
        for x in other.addresslist:
            if x in self.addresslist:
                self.addresslist.remove(x)
        return self

    def __getitem__(self, index):
        return self.addresslist[index]


def _sanitize(string):
    """Turn any escaped bytes into unicode "unknown" characters."""
    original_bytes = string.encode("utf-8", "surrogateescape")
    return original_bytes.decode("utf-8", "replace")


def _iter_escaped_chars(addr):
    """Yield (position, character) with escapes kept together."""
    pos = 0
    escape = False
    for pos, ch in enumerate(addr):
        if escape:
            yield (pos, "\\" + ch)
            escape = False
        elif ch == "\\":
            escape = True
        else:
            yield (pos, ch)
    if escape:
        yield (pos, "\\")


def _strip_quoted_realnames(addr):
    """Strip the real names that appear between quotes."""
    if '"' not in addr:
        return addr

    start = 0
    open_pos = None
    result = []
    for pos, ch in _iter_escaped_chars(addr):
        if ch == '"':
            if open_pos is None:
                open_pos = pos
            else:
                if start != open_pos:
                    result.append(addr[start:open_pos])
                start = pos + 1
                open_pos = None

    if start < len(addr):
        result.append(addr[start:])

    return "".join(result)


supports_strict_parsing = True


def _check_parenthesis(addr):
    # A parenthesis inside a quoted real name is part of the name, not a
    # comment delimiter.
    addr = _strip_quoted_realnames(addr)

    opens = 0
    for pos, ch in _iter_escaped_chars(addr):
        if ch == "(":
            opens += 1
        elif ch == ")":
            opens -= 1
            if opens < 0:
                return False
    return opens == 0


def _pre_parse_validation(email_header_fields):
    accepted_values = []
    for v in email_header_fields:
        if not _check_parenthesis(v):
            v = "('', '')"
        accepted_values.append(v)

    return accepted_values


def _post_parse_validation(parsed_email_header_tuples):
    accepted_values = []
    # A correctly formed domain-literal would have been consumed, so an [
    # that survives means the address failed to parse.
    for v in parsed_email_header_tuples:
        if "[" in v[1]:
            v = ("", "")
        accepted_values.append(v)

    return accepted_values


def getaddresses(fieldvalues, *, strict=True):
    """Return a list of (REALNAME, EMAIL) or ('', '') for each fieldvalue.

    When a fieldvalue fails to parse, the pair ('', '') takes its place.
    """
    if not strict:
        all = COMMASPACE.join(str(v) for v in fieldvalues)
        a = AddressList(all)
        return a.addresslist

    fieldvalues = [str(v) for v in fieldvalues]
    fieldvalues = _pre_parse_validation(fieldvalues)
    addr = COMMASPACE.join(fieldvalues)
    a = AddressList(addr)
    result = _post_parse_validation(a.addresslist)

    # A comma inside a quoted real name is not a separator, so strip the
    # quoted runs before counting the addresses the input claimed to have.
    n = 0
    for v in fieldvalues:
        v = _strip_quoted_realnames(v)
        n += 1 + v.count(",")
    if len(result) != n:
        return [("", "")]

    return result


def parseaddr(addr, *, strict=True):
    """Parse addr into its real name and email address parts.

    A parse failure is reported as ('', '') rather than an exception.
    """
    if not strict:
        addrs = AddressList(addr).addresslist
        if not addrs:
            return ("", "")
        return addrs[0]

    if isinstance(addr, list):
        addr = addr[0]

    if not isinstance(addr, str):
        return ("", "")

    addr = _pre_parse_validation([addr])[0]
    addrs = _post_parse_validation(AddressList(addr).addresslist)

    if not addrs or len(addrs) > 1:
        return ("", "")

    return addrs[0]


def formataddr(pair, charset="utf-8"):
    """The inverse of parseaddr: build a header value from a pair."""
    name, address = pair
    # An address must be ASCII, so a non-ASCII one is an error rather than
    # something to encode.
    address.encode("ascii")
    if name:
        try:
            name.encode("ascii")
        except UnicodeEncodeError:
            if isinstance(charset, str):
                from email.charset import Charset

                charset = Charset(charset)
            encoded_name = charset.header_encode(name)
            return "%s <%s>" % (encoded_name, address)
        else:
            quotes = ""
            if specialsre.search(name):
                quotes = '"'
            name = escapesre.sub(r"\\\g<0>", name)
            return "%s%s%s <%s>" % (quotes, name, quotes, address)
    return address


def _format_timetuple_and_zone(timetuple, zone):
    return "%s, %02d %s %04d %02d:%02d:%02d %s" % (
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][timetuple[6]],
        timetuple[2],
        [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][timetuple[1] - 1],
        timetuple[0],
        timetuple[3],
        timetuple[4],
        timetuple[5],
        zone,
    )


def formatdate(timeval=None, localtime=False, usegmt=False):
    """Return a date string as specified by RFC 2822.

    For example Fri, 09 Nov 2001 01:08:47 -0000.

    timeval is a floating-point time value as accepted by gmtime; the
    current time is used when it is omitted. localtime asks for the local
    zone, and usegmt writes GMT instead of +0000, which is what HTTP
    headers want.
    """
    if timeval is None:
        timeval = time.time()
    dt = datetime.datetime.fromtimestamp(timeval, datetime.timezone.utc)

    if localtime:
        dt = dt.astimezone()
        usegmt = False
    elif not usegmt:
        dt = dt.replace(tzinfo=None)
    return format_datetime(dt, usegmt)


def format_datetime(dt, usegmt=False):
    """Turn a datetime into a date string as specified in RFC 2822."""
    now = dt.timetuple()
    if usegmt:
        if dt.tzinfo is None or dt.tzinfo != datetime.timezone.utc:
            raise ValueError("usegmt option requires a UTC datetime")
        zone = "GMT"
    elif dt.tzinfo is None:
        zone = "-0000"
    else:
        zone = dt.strftime("%z")
    return _format_timetuple_and_zone(now, zone)


def make_msgid(idstring=None, domain=None):
    """Return a string suitable for an RFC 2822 compliant Message-ID."""
    timeval = int(time.time() * 100)
    pid = os.getpid()
    randint = random.getrandbits(64)
    if idstring is None:
        idstring = ""
    else:
        idstring = "." + idstring
    if domain is None:
        domain = _getfqdn()
    return "<%d.%d.%d%s@%s>" % (timeval, pid, randint, idstring, domain)


def _getfqdn():
    """The fully qualified host name, or localhost when it is unknown."""
    try:
        import socket

        return socket.getfqdn()
    except Exception:
        return "localhost"


def parsedate_to_datetime(data):
    """Parse an RFC 2822 date into an aware datetime."""
    parsed_date_tz = _parsedate_tz(data)
    if parsed_date_tz is None:
        raise ValueError('Invalid date value or format "%s"' % str(data))
    dtuple = parsed_date_tz[:9]
    tz = parsed_date_tz[9]
    try:
        if tz is None:
            return datetime.datetime(*dtuple[:6])
        return datetime.datetime(
            *dtuple[:6], tzinfo=datetime.timezone(datetime.timedelta(seconds=tz))
        )
    except OverflowError as exc:
        raise ValueError('Invalid date value or format "%s"' % str(data)) from exc


# ---------------------------------------------------------------------------
# RFC 2231 parameter encoding
# ---------------------------------------------------------------------------


def decode_rfc2231(s):
    """Decode a string according to RFC 2231."""
    parts = s.split(TICK, 2)
    if len(parts) <= 2:
        return [None, None, s]
    return parts


def encode_rfc2231(s, charset=None, language=None):
    """Encode a string according to RFC 2231.

    With neither a charset nor a language the string is returned as it is;
    with only a charset the language is the empty string.
    """
    s = urllib.parse.quote(s, safe="", encoding=charset or "ascii")
    if charset is None and language is None:
        return s
    if language is None:
        language = ""
    return "%s'%s'%s" % (charset, language, s)


rfc2231_continuation = re.compile(r"^(?P<name>\w+)\*((?P<num>[0-9]+)\*?)?$", re.ASCII)


def decode_params(params):
    """Decode a parameter list according to RFC 2231.

    params is a sequence of 2-tuples of (name, value).
    """
    new_params = [params[0]]
    # Each name maps to its continuations, as (number, value, was-encoded).
    rfc2231_params = {}
    for name, value in params[1:]:
        encoded = name.endswith("*")
        value = unquote(value)
        mo = rfc2231_continuation.match(name)
        if mo:
            name = mo.group("name")
            num = mo.group("num")
            if num is not None:
                num = int(num)
            rfc2231_params.setdefault(name, []).append((num, value, encoded))
        else:
            new_params.append((name, '"%s"' % quote(value)))
    if rfc2231_params:
        for name, continuations in rfc2231_params.items():
            value = []
            extended = False
            # A numbered continuation sorts by number, and an unnumbered one
            # counts as zero unless there is already a real zero.
            has_zero = any(x[0] == 0 for x in continuations)
            if has_zero:
                continuations = [x for x in continuations if x[0] is not None]
            else:
                continuations = [(x[0] or 0, x[1], x[2]) for x in continuations]
            continuations.sort(key=lambda x: x[0])
            for num, s, encoded in continuations:
                if encoded:
                    # Decoding as latin-1 keeps each %-escape as the octet it
                    # names, which is what a reassembled value needs.
                    s = urllib.parse.unquote(s, encoding="latin-1")
                    extended = True
                value.append(s)
            value = quote(EMPTYSTRING.join(value))
            if extended:
                charset, language, value = decode_rfc2231(value)
                new_params.append((name, (charset, language, '"%s"' % value)))
            else:
                new_params.append((name, '"%s"' % value))
    return new_params


def collapse_rfc2231_value(value, errors="replace", fallback_charset="us-ascii"):
    """Turn a decoded RFC 2231 parameter into the text it names."""
    if not isinstance(value, tuple) or len(value) != 3:
        return unquote(value)
    charset, language, text = value
    if charset is None:
        # An unparsable value still has to produce something, so decode it as
        # the fallback charset the caller named.
        charset = fallback_charset
    try:
        return text.encode("latin-1").decode(charset, errors)
    except LookupError:
        return unquote(text)


def localtime(dt=None):
    """Return the local time as an aware datetime.

    Without an argument the current time is used; a naive dt is assumed to
    already be in local time.
    """
    if dt is None:
        dt = datetime.datetime.now()
    return dt.astimezone()


def _has_surrogates(s):
    """Return True if s may contain surrogate-escaped binary data.

    Only surrogates can stop UTF-8 from encoding a string, so a successful
    encode is the fastest proof that there are none.
    """
    try:
        s.encode()
        return False
    except UnicodeEncodeError:
        return True
