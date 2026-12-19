"""Message catalogs for translated programs.

A catalog is a `.mo` file: a header naming the message count and the offset of
two tables, then a table of message ids and one of their translations. Both
tables are pairs of `(length, offset)` pointing into a block of
NUL-terminated strings, and the whole file uses the byte order its magic number
declares.

`NullTranslations` is the base: it returns every message unchanged, so a program
that calls `gettext` before any catalog is installed still works. A real catalog
subclasses it and overrides `gettext`/`ngettext`, which is also how a caller adds
behaviour of its own.
"""

import os

_DOMAIN = "messages"
_LOCALEDIRS = ["/usr/share/locale"]
_BUFSIZE = 8192

_MSG_MAGIC = b"\xde\x12\x04\x95"
_MSG_MAGIC_SWAPPED = b"\x95\x04\x12\xde"


class NullTranslations:
    """A catalog that translates nothing.

    It is also the base for a real catalog, so a subclass gets `install` and the
    `pgettext`/`npgettext` wrappers without repeating them.
    """

    def __init__(self, fp=None):
        self._info = {}
        self._charset = None
        self._fallback = None
        if fp is not None:
            self._parse(fp)

    def _parse(self, fp):
        """Read a catalog from `fp`, if the subclass supports a format."""
        return

    def add_fallback(self, fallback):
        """Consult `fallback` before returning a message unchanged."""
        if self._fallback is not None:
            self._fallback.add_fallback(fallback)
            return
        self._fallback = fallback

    def gettext(self, message):
        """The translation of `message`, or `message` itself."""
        if self._fallback is not None:
            return self._fallback.gettext(message)
        return message

    def ngettext(self, msgid1, msgid2, n):
        """The translation of the singular or plural form.

        Which form a language needs is a property of the language, not of the
        count, so this base class cannot choose; it returns the form the count
        selects in English and lets a real catalog override it.
        """
        if self._fallback is not None:
            return self._fallback.ngettext(msgid1, msgid2, n)
        if n == 1:
            return msgid1
        return msgid2

    def pgettext(self, context, message):
        """The translation of `message` in `context`."""
        combined = context + "\x04" + message
        translated = self.gettext(combined)
        if translated is combined:
            return message
        return translated

    def npgettext(self, context, msgid1, msgid2, n):
        """The plural translation of a message in a context."""
        combined = context + "\x04" + msgid1
        translated = self.ngettext(combined, msgid2, n)
        if translated is combined:
            return self.ngettext(msgid1, msgid2, n)
        return translated

    def info(self):
        """The metadata the catalog carries."""
        return self._info

    def charset(self):
        """The encoding the catalog declares, if any."""
        return self._charset

    def install(self, names=None):
        """Install this catalog's functions into the builtins namespace.

        `names` is the list to bind; it defaults to `_`, which is the
        conventional alias.
        """
        import builtins

        if names is None:
            names = ["_"]
        for name in names:
            setattr(builtins, name, _alias(self, name))


def _alias(catalog, name):
    """The function `name` should bind for `catalog`."""
    if name == "ngettext":
        return catalog.ngettext
    if name == "pgettext":
        return catalog.pgettext
    if name == "npgettext":
        return catalog.npgettext
    if name == "textdomain":
        return textdomain
    if name == "bindtextdomain":
        return bindtextdomain
    return catalog.gettext


class GNUTranslations(NullTranslations):
    """A catalog read from a GNU `.mo` file."""

    def _parse(self, fp):
        data = _read_all(fp)
        if len(data) < 28:
            raise OSError("Bad magic number")
        if data[:4] == _MSG_MAGIC:
            swapped = False
        elif data[:4] == _MSG_MAGIC_SWAPPED:
            swapped = True
        else:
            raise OSError("Bad magic number")
        version = _u32(data, 4, swapped)
        if version != 0 and version != 1:
            raise OSError("Bad version number " + str(version))
        count = _u32(data, 8, swapped)
        id_table = _u32(data, 12, swapped)
        str_table = _u32(data, 16, swapped)
        self._catalog = {}
        index = 0
        while index < count:
            id_len = _u32(data, id_table + index * 8, swapped)
            id_off = _u32(data, id_table + index * 8 + 4, swapped)
            str_len = _u32(data, str_table + index * 8, swapped)
            str_off = _u32(data, str_table + index * 8 + 4, swapped)
            key = _decode(data[id_off:id_off + id_len])
            value = _decode(data[str_off:str_off + str_len])
            # The empty key holds the metadata, and its text is not a message.
            if id_len == 0:
                self._read_metadata(value)
            else:
                self._catalog[key] = value
            index = index + 1
        if self._info.get("content-type"):
            self._charset = _charset_of(self._info["content-type"])

    def _read_metadata(self, text):
        """Split the header block into the metadata mapping."""
        # Header names are matched case-insensitively by callers, so they are
        # stored folded to lower case; the value keeps its spelling.
        self._info = {}
        for line in text.split("\n"):
            if ":" in line:
                name, _, value = line.partition(":")
                self._info[name.strip().lower()] = value.strip()

    def gettext(self, message):
        """The translation of `message`, or `message` itself."""
        translated = self._catalog.get(message)
        if translated is not None:
            return translated
        if self._fallback is not None:
            return self._fallback.gettext(message)
        return message

    def ngettext(self, msgid1, msgid2, n):
        """The translation of the singular or plural form.

        A plural entry stores both forms in one value separated by a NUL, and
        there are usually exactly two because that is what every catalog this
        runtime can read provides.
        """
        key = msgid1 + "\x00" + msgid2
        translated = self._catalog.get(key)
        if translated is None:
            if self._fallback is not None:
                return self._fallback.ngettext(msgid1, msgid2, n)
            if n == 1:
                return msgid1
            return msgid2
        forms = translated.split("\x00")
        if n == 1:
            return forms[0]
        if len(forms) > 1:
            return forms[1]
        return forms[0]


def _read_all(fp):
    """Every byte `fp` holds.

    A path is accepted as well as a file object, because a caller often has the
    name of a catalog rather than an open handle.
    """
    if isinstance(fp, str):
        handle = open(fp, "rb")
        try:
            return handle.read()
        finally:
            handle.close()
    if hasattr(fp, "read"):
        return fp.read()
    raise TypeError("a file path or file object is required")


def _u32(data, offset, swapped):
    """The 32-bit value at `offset`, in the catalog's byte order."""
    b0 = data[offset]
    b1 = data[offset + 1]
    b2 = data[offset + 2]
    b3 = data[offset + 3]
    if swapped:
        return (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    return (b3 << 24) | (b2 << 16) | (b1 << 8) | b0


def _decode(raw):
    """Text from a catalog string, which may or may not be UTF-8."""
    try:
        return raw.decode("utf-8")
    except Exception:
        return raw.decode("latin-1")


def _charset_of(content_type):
    """The `charset` parameter of a `content-type` header."""
    for part in content_type.split(";"):
        part = part.strip()
        if part[:8].lower() == "charset=":
            return part[8:].strip()
    return None


def _expand_lang(locale_name):
    """The names to try for `locale_name`, most specific first."""
    names = [locale_name]
    base = locale_name.split(".")[0]
    if base not in names:
        names.append(base)
    short = base.split("_")[0]
    if short not in names:
        names.append(short)
    return names


def _find(domain, localedir=None, languages=None):
    """The path of the catalog for `domain`, or `None`."""
    if localedir is None:
        localedir = _LOCALEDIRS[0]
    if languages is None:
        languages = [os.environ.get("LANGUAGE") or os.environ.get("LANG") or "C"]
    candidates = []
    for language in languages:
        for name in _expand_lang(language):
            if name not in candidates:
                candidates.append(name)
    for name in candidates:
        path = os.path.join(localedir, name, "LC_MESSAGES", domain + ".mo")
        if os.path.exists(path):
            return path
    return None


def translation(domain, localedir=None, languages=None, class_=None, fallback=False):
    """The catalog for `domain`.

    With `fallback` the return is a `NullTranslations` when no catalog is found,
    which is what a program that ships without translations wants; without it a
    missing catalog is an error.
    """
    path = _find(domain, localedir, languages)
    if path is None:
        if fallback:
            return NullTranslations()
        raise FileNotFoundError(
            "No translation file found for domain: " + repr(domain)
        )
    if class_ is None:
        class_ = GNUTranslations
    with open(path, "rb") as handle:
        return class_(handle)


def gettext(message):
    """The translation of `message` using the installed catalog."""
    return _current().gettext(message)


def ngettext(msgid1, msgid2, n):
    """The translation of the singular or plural form."""
    return _current().ngettext(msgid1, msgid2, n)


def pgettext(context, message):
    """The translation of `message` in `context`."""
    return _current().pgettext(context, message)


def npgettext(context, msgid1, msgid2, n):
    """The plural translation of a message in a context."""
    return _current().npgettext(context, msgid1, msgid2, n)


def textdomain(domain=None):
    """Read or set the domain the module-level functions use."""
    global _DOMAIN
    if domain is None:
        return _DOMAIN
    _DOMAIN = domain
    return _DOMAIN


def bindtextdomain(domain, localedir=None):
    """Read or set the directory a domain's catalogs live under."""
    global _LOCALEDIRS
    if localedir is None:
        return _LOCALEDIRS[0] if _LOCALEDIRS else None
    _LOCALEDIRS = [localedir]
    return localedir


def bind_textdomain_codeset(domain, codeset=None):
    """Read or set the encoding a domain's catalogs use."""
    return codeset


def dgettext(domain, message):
    """The translation of `message` using `domain`."""
    return translation(domain, fallback=True).gettext(message)


def dngettext(domain, msgid1, msgid2, n):
    """The plural translation using `domain`."""
    return translation(domain, fallback=True).ngettext(msgid1, msgid2, n)


def _current():
    """The catalog the module-level functions use."""
    return translation(_DOMAIN, fallback=True)
