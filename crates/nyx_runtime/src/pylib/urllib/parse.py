"""`urllib.parse`, for splitting, joining and escaping URLs.

The functions that matter at run time are here: the two splitters, the two
unsplitters, the quoting family and `urlencode`. The parsers return the same
six- or five-field results CPython does, and a result is a tuple, so unpacking
works the way code expects.
"""

_ALWAYS_SAFE = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-~"
)

_HEX = "0123456789ABCDEF"

# Sub-delimiters and the punctuation RFC 3986 allows in a path. `quote` leaves
# them alone; `quote_plus` adds `+` for a space.
_PATH_SAFE = "/:@&=+$,;"


def _bytes_of(item, encoding, errors):
    if isinstance(item, bytes):
        return item
    if not isinstance(item, str):
        raise TypeError("quote() expects str or bytes, got %r" % (type(item).__name__,))
    return item.encode(encoding, errors)


def _escape(data, safe):
    out = []
    for b in data:
        c = chr(b)
        if c in safe:
            out.append(c)
        else:
            out.append("%" + _HEX[b >> 4] + _HEX[b & 15])
    return "".join(out)


def quote(string, safe="/", encoding=None, errors=None):
    """Percent-encodes the characters that are not safe in a URL component."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    data = _bytes_of(string, encoding, errors)
    allowed = set(_ALWAYS_SAFE)
    for c in safe:
        allowed.add(c)
    return _escape(data, allowed)


def quote_plus(string, safe="", encoding=None, errors=None):
    """`quote` with a space written as `+`, the form a query string uses."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    data = _bytes_of(string, encoding, errors)
    allowed = set(_ALWAYS_SAFE)
    for c in safe:
        allowed.add(c)
    out = []
    for b in data:
        if b == 32:
            out.append("+")
        else:
            c = chr(b)
            if c in allowed:
                out.append(c)
            else:
                out.append("%" + _HEX[b >> 4] + _HEX[b & 15])
    return "".join(out)


def _is_hex(text):
    """Whether both characters are hexadecimal digits."""
    for c in text:
        if c not in "0123456789abcdefABCDEF":
            return False
    return True


def _unhex(text):
    hi = "0123456789abcdef".index(text[0].lower())
    lo = "0123456789abcdef".index(text[1].lower())
    return hi * 16 + lo


def unquote(string, encoding="utf-8", errors="replace"):
    """Reverses `quote`: every `%XX` becomes the byte it names."""
    if not string:
        return string
    # A list of ints stands in for a `bytearray`, which this tier does not have.
    # `bytes()` accepts any iterable of ints, so the conversion is free.
    raw = []
    i = 0
    n = len(string)
    while i < n:
        c = string[i]
        if c == "%" and i + 2 < n and _is_hex(string[i + 1 : i + 3]):
            raw.append(_unhex(string[i + 1 : i + 3]))
            i = i + 3
        else:
            for b in c.encode(encoding, errors):
                raw.append(b)
            i = i + 1
    return bytes(raw).decode(encoding, errors)


def unquote_plus(string, encoding="utf-8", errors="replace"):
    """`unquote` with `+` read back as a space, matching `quote_plus`."""
    return unquote(string.replace("+", " "), encoding, errors)


def urlencode(query, doseq=False, safe="", encoding=None, errors=None):
    """Builds a query string from a mapping or a sequence of pairs."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "strict"
    if hasattr(query, "items"):
        items = query.items()
    else:
        items = query
    out = []
    for pair in items:
        key = pair[0]
        value = pair[1]
        k = quote_plus(str(key), safe, encoding, errors)
        if doseq and isinstance(value, (list, tuple)):
            for v in value:
                out.append(k + "=" + quote_plus(str(v), safe, encoding, errors))
        else:
            out.append(k + "=" + quote_plus(str(value), safe, encoding, errors))
    return "&".join(out)


class SplitResult:
    """The result of a URL split.

    CPython returns a `SplitResult`, a `tuple` subclass that also allows
    `parts.hostname`. Subclassing `tuple` is not possible here, so the fields
    are held in a tuple that is iterated, indexed and compared, which is what
    unpacking and most comparisons need. § deviation 26 records the difference.
    """

    _fields = ("scheme", "netloc", "path", "query", "fragment")

    def __init__(self, *values):
        self._t = values

    def __iter__(self):
        return iter(self._t)

    def __len__(self):
        return len(self._t)

    def __getitem__(self, index):
        return self._t[index]

    def __eq__(self, other):
        if isinstance(other, tuple):
            return self._t == other
        if isinstance(other, SplitResult):
            return self._t == other._t
        return NotImplemented

    def __hash__(self):
        return hash(self._t)

    @property
    def scheme(self):
        return self._t[0]

    @property
    def netloc(self):
        return self._t[1]

    @property
    def path(self):
        return self._t[2]

    @property
    def query(self):
        return self._t[3]

    @property
    def fragment(self):
        return self._t[4]

    def geturl(self):
        return urlunsplit(self._t)

    def _render(self, names):
        parts = []
        i = 0
        for name in names:
            parts.append(name + "=" + repr(self._t[i]))
            i = i + 1
        return type(self).__name__ + "(" + ", ".join(parts) + ")"

    def __repr__(self):
        return self._render(self._fields)


class ParseResult(SplitResult):
    """The result of `urlparse`: a split plus the `;params` field."""

    _fields = ("scheme", "netloc", "path", "params", "query", "fragment")

    @property
    def params(self):
        return self._t[3]

    @property
    def query(self):
        return self._t[4]

    @property
    def fragment(self):
        return self._t[5]

    def geturl(self):
        return urlunparse(self._t)


def urlsplit(url):
    """Splits a URL into scheme, netloc, path, query and fragment."""
    fragment = ""
    query = ""
    scheme = ""
    netloc = ""
    rest = url
    i = rest.find("#")
    if i >= 0:
        fragment = rest[i + 1 :]
        rest = rest[:i]
    i = rest.find("?")
    if i >= 0:
        query = rest[i + 1 :]
        rest = rest[:i]
    # The scheme ends at the first colon, and the part before it must look like
    # a scheme: a letter, then letters, digits, `+`, `-` or `.`. Splitting on
    # `://` instead would miss `mailto:`, and keeping the `//` in `rest` is what
    # makes the authority branch below see it.
    i = rest.find(":")
    if i > 0:
        candidate = rest[:i]
        ok = candidate[0].isalpha()
        for c in candidate:
            if not (c.isalnum() or c in "+-."):
                ok = False
        if ok:
            scheme = candidate.lower()
            rest = rest[i + 1 :]
    if rest.startswith("//"):
        rest = rest[2 :]
        i = rest.find("/")
        if i >= 0:
            netloc = rest[:i]
            rest = rest[i:]
        else:
            netloc = rest
            rest = ""
    return SplitResult(scheme, netloc, rest, query, fragment)


def urlparse(url):
    """`urlsplit` plus the `;params` field of the last path segment."""
    parts = urlsplit(url)
    path = parts.path
    params = ""
    i = path.find(";")
    if i >= 0:
        params = path[i + 1 :]
        path = path[:i]
    return ParseResult(parts.scheme, parts.netloc, path, params, parts.query, parts.fragment)


def urlunsplit(parts):
    """Joins the five fields back into a URL."""
    scheme = parts[0]
    netloc = parts[1]
    path = parts[2]
    query = parts[3]
    fragment = parts[4]
    out = ""
    if scheme:
        out = scheme + "://"
    if netloc or scheme:
        out = out + netloc
    out = out + path
    if query:
        out = out + "?" + query
    if fragment:
        out = out + "#" + fragment
    return out


def urlunparse(parts):
    """Joins the six fields `urlparse` produced."""
    path = parts[2]
    if parts[3]:
        path = path + ";" + parts[3]
    return urlunsplit((parts[0], parts[1], path, parts[4], parts[5]))


def urljoin(base, url, allow_fragments=True):
    """Resolves `url` against `base`, following RFC 3986 section 5.2."""
    if not base:
        return url
    if not url:
        return base
    b = urlsplit(base)
    u = urlsplit(url)
    if u.scheme and u.scheme != b.scheme:
        return url
    if u.netloc:
        return urlunsplit((b.scheme, u.netloc, u.path, u.query, u.fragment))
    if not u.path:
        query = u.query if u.query else b.query
        if not allow_fragments:
            return urlunsplit((b.scheme, b.netloc, b.path, query, ""))
        return urlunsplit((b.scheme, b.netloc, b.path, query, u.fragment))
    if u.path.startswith("/"):
        path = u.path
    else:
        base_path = b.path
        i = base_path.rfind("/")
        if i >= 0:
            path = base_path[: i + 1] + u.path
        else:
            path = "/" + u.path
    path = _remove_dot_segments(path)
    fragment = u.fragment if allow_fragments else ""
    return urlunsplit((b.scheme, b.netloc, path, u.query, fragment))


def _remove_dot_segments(path):
    """Collapses `.` and `..` the way a URL resolution requires."""
    if not path:
        return path
    absolute = path.startswith("/")
    trailing = path.endswith("/") or path.endswith("/.") or path.endswith("/..")
    out = []
    for segment in path.split("/"):
        if segment == "" or segment == ".":
            continue
        if segment == "..":
            if out:
                out.pop()
            continue
        out.append(segment)
    joined = "/".join(out)
    if absolute:
        joined = "/" + joined
    if trailing and not joined.endswith("/"):
        joined = joined + "/"
    return joined


def parse_qs(qs, keep_blank_values=False, strict_parsing=False, encoding=None, errors=None):
    """Parses a query string into a dict of name to list of values."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "replace"
    out = {}
    if not qs:
        return out
    for pair in qs.split("&"):
        if not pair:
            continue
        i = pair.find("=")
        if i >= 0:
            name = pair[:i]
            value = pair[i + 1 :]
        else:
            if strict_parsing:
                raise ValueError("bad query field: %r" % (pair,))
            name = pair
            value = ""
        if not value and not keep_blank_values:
            continue
        name = unquote_plus(name, encoding, errors)
        value = unquote_plus(value, encoding, errors)
        if name in out:
            out[name].append(value)
        else:
            out[name] = [value]
    return out


def parse_qsl(qs, keep_blank_values=False, strict_parsing=False, encoding=None, errors=None):
    """Parses a query string into a list of name/value pairs."""
    if encoding is None:
        encoding = "utf-8"
    if errors is None:
        errors = "replace"
    out = []
    if not qs:
        return out
    for pair in qs.split("&"):
        if not pair:
            continue
        i = pair.find("=")
        if i >= 0:
            name = pair[:i]
            value = pair[i + 1 :]
        else:
            if strict_parsing:
                raise ValueError("bad query field: %r" % (pair,))
            name = pair
            value = ""
        if not value and not keep_blank_values:
            continue
        a = unquote_plus(name, encoding, errors)
        b = unquote_plus(value, encoding, errors)
        out.append((a, b))
    return out
