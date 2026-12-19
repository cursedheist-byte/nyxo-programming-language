""
# HTML character entity reference handling.

__all__ = ["escape", "unescape"]

import re as _re
from html.entities import html5 as _html5


def escape(s, quote=True):
    s = s.replace("&", "&amp;")
    s = s.replace("<", "&lt;")
    s = s.replace(">", "&gt;")
    if quote:
        s = s.replace('"', "&quot;")
        s = s.replace("'", "&#x27;")
    return s


# The numeric references the standard maps to something other than the code
# point itself. The 0x80-0x9f block is Windows-1252 compatibility.
_invalid_charrefs = {}
_invalid_charrefs[0x00] = "�"
_invalid_charrefs[0x0D] = chr(13)
_invalid_charrefs[0x80] = "€"
_invalid_charrefs[0x81] = chr(0x81)
_invalid_charrefs[0x82] = "‚"
_invalid_charrefs[0x83] = "ƒ"
_invalid_charrefs[0x84] = "„"
_invalid_charrefs[0x85] = "…"
_invalid_charrefs[0x86] = "†"
_invalid_charrefs[0x87] = "‡"
_invalid_charrefs[0x88] = "ˆ"
_invalid_charrefs[0x89] = "‰"
_invalid_charrefs[0x8A] = "Š"
_invalid_charrefs[0x8B] = "‹"
_invalid_charrefs[0x8C] = "Œ"
_invalid_charrefs[0x8D] = chr(0x8D)
_invalid_charrefs[0x8E] = "Ž"
_invalid_charrefs[0x8F] = chr(0x8F)
_invalid_charrefs[0x90] = chr(0x90)
_invalid_charrefs[0x91] = "‘"
_invalid_charrefs[0x92] = "’"
_invalid_charrefs[0x93] = "“"
_invalid_charrefs[0x94] = "”"
_invalid_charrefs[0x95] = "•"
_invalid_charrefs[0x96] = "–"
_invalid_charrefs[0x97] = "—"
_invalid_charrefs[0x98] = "˜"
_invalid_charrefs[0x99] = "™"
_invalid_charrefs[0x9A] = "š"
_invalid_charrefs[0x9B] = "›"
_invalid_charrefs[0x9C] = "œ"
_invalid_charrefs[0x9D] = chr(0x9D)
_invalid_charrefs[0x9E] = "ž"
_invalid_charrefs[0x9F] = "Ÿ"

_invalid_codepoints = (
    {0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8}
    | {c for c in range(0xE, 0x20)}
    | {c for c in range(0x7F, 0xA0)}
    | {c for c in range(0xFDD0, 0xFDF0)}
    | {plane * 0x10000 + 0xFFFE for plane in range(17)}
    | {plane * 0x10000 + 0xFFFF for plane in range(17)}
    | {0xB}
)

# The semicolon is optional, so `&#65` and `&amp` decode too. A named
# reference is at most 32 characters and stops at whitespace, `<`, `&`, `#`.
_charref = _re.compile(
    r"&(#[0-9]+;?" r"|#[xX][0-9a-fA-F]+;?" r"|[^\t\n\f <&#;]{1,32};?)"
)


def _replace_charref(s):
    s = s.group(1)
    if s[0] == "#":
        if s[1] in "xX":
            num = int(s[2:].rstrip(";"), 16)
        else:
            num = int(s[1:].rstrip(";"))
        if num in _invalid_charrefs:
            return _invalid_charrefs[num]
        if 0xD800 <= num <= 0xDFFF or num > 0x10FFFF:
            return "�"
        if num in _invalid_codepoints:
            return ""
        return chr(num)
    # Longest defined prefix wins; the rest is kept.
    if s in _html5:
        return _html5[s]
    for x in range(len(s) - 1, 1, -1):
        if s[:x] in _html5:
            return _html5[s[:x]] + s[x:]
    return "&" + s


def unescape(s):
    if "&" not in s:
        return s
    return _charref.sub(_replace_charref, s)
