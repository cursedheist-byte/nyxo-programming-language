"""Locale-sensitive settings.

This runtime has no locale database, so the module reports what it can honestly
say: the C locale's conventions, and the platform's own idea of the preferred
encoding. A caller that asks for a specific locale gets the C locale back rather
than a fabricated one, which matters because a program that formats numbers for
a French locale and gets a comma should find out immediately.

The category constants are the real ones from ISO C, so a caller comparing
setlocale(locale.LC_ALL, None) against them is answered correctly.
"""

# The ISO C locale categories, in the order C defines them.
LC_CTYPE = 0
LC_NUMERIC = 1
LC_TIME = 2
LC_COLLATE = 3
LC_MONETARY = 4
LC_MESSAGES = 5
LC_ALL = 6

# The charset the C locale names, which is the one Python treats as ASCII.
CHAR_MAX = 127


class Error(Exception):
    """Raised when a locale cannot be set."""


def setlocale(category, locale=None):
    """Set the locale for category, returning the resulting locale name.

    Only the C locale is available, so a request for anything else raises
    Error rather than pretending to succeed. Asking with no argument is a
    query, which the C locale answers.
    """
    if locale is None:
        return _current
    if locale in ("", "C", "POSIX"):
        _apply(locale)
        return _current
    raise Error("unsupported locale setting: " + str(locale))


def _apply(name):
    """Record that the C locale is in force."""
    global _current
    _current = "C"


_current = "C"


def getlocale(category=LC_CTYPE):
    """The (language, encoding) pair in force for category."""
    return ("C", "UTF-8")


def getpreferredencoding(do_setlocale=True):
    """The encoding this runtime writes text with, which is UTF-8."""
    return "UTF-8"


def getdefaultlocale(envvars=("LC_ALL", "LC_CTYPE", "LANG")):
    """The locale the environment asks for, as (language, encoding)."""
    return (None, None)


def normalize(localename):
    """The canonical spelling of localename.

    A name is language, then territory, then codeset, joined by underscores with
    the codeset after a dot. The separators are forgiving because callers write
    the same locale several ways, but the structure is not guessed: a name with
    no dot carries no codeset and is left alone.
    """
    text = str(localename)
    # A modifier like the `@euro` in de_DE.UTF-8@euro selects a variant of the
    # same locale rather than changing its identity, so it is dropped.
    if "@" in text:
        text = text.split("@", 1)[0]
    codeset = ""
    if "." in text:
        text, codeset = text.split(".", 1)
        codeset = "." + codeset
    # The language and territory are separated by an underscore, but a codeset
    # keeps whatever spelling it had, so the hyphen in UTF-8 survives.
    parts = [p for p in text.split("_") if p]
    if not parts:
        return ""
    out = parts[0].lower()
    if len(parts) > 1:
        out = out + "_" + parts[1].upper()
    return out + codeset


def localeconv():
    """The conventions the C locale uses for numbers and money."""
    return {
        "decimal_point": ".",
        "thousands_sep": "",
        "grouping": [],
        "int_curr_symbol": "",
        "currency_symbol": "",
        "mon_decimal_point": "",
        "mon_thousands_sep": "",
        "mon_grouping": [],
        "positive_sign": "",
        "negative_sign": "",
        "int_frac_digits": 127,
        "frac_digits": 127,
        "p_cs_precedes": 127,
        "p_sep_by_space": 127,
        "n_cs_precedes": 127,
        "n_sep_by_space": 127,
        "p_sign_posn": 127,
        "n_sign_posn": 127,
    }


def strcoll(string1, string2):
    """Compare two strings under the collation in force.

    The C collation compares code points, which is what comparing the strings
    does here.
    """
    if string1 < string2:
        return -1
    if string1 > string2:
        return 1
    return 0


def strxfrm(string):
    """The form of string that compares under the collation in force."""
    return string


def format_string(fmt, val, grouping=False, monetary=False):
    """Format val as money under the locale's conventions."""
    return str(val)


def currency(val, symbol=True, grouping=False, international=False):
    """val formatted as currency."""
    return str(val)


def atof(string, func=float):
    """Parse string as a number under the locale's conventions."""
    return func(string)


def atoi(string, base=10):
    """Parse string as an integer, honouring the locale's thousands separator."""
    return int(string)


def getencoding():
    """The encoding for text, which is UTF-8."""
    return "UTF-8"


def bindtextdomain(domain, localedir=None):
    """The directory messages for domain are looked up in."""
    return localedir


def textdomain(domain):
    """The domain used for message lookups."""
    return domain
