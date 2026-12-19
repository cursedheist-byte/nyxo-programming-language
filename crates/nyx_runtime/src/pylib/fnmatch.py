"""Unix shell-style filename matching.

The patterns are not regular expressions: `*` matches any run of characters
including separators, `?` matches one character, and `[...]` matches one
character from a set. None of these are the same as their regex meaning, which
is why `fnmatch` cannot be written as a thin wrapper over `re`.
"""


def _match_charset(name, i, pattern, j):
    """Match `pattern[j]`-onward as a `[...]` set against `name[i]`.

    Returns the pattern index after the closing bracket and whether the
    character matched, or `None` when the set is malformed.
    """
    j = j + 1
    negate = False
    if j < len(pattern) and pattern[j] in "!^":
        negate = True
        j = j + 1
    matched = False
    # A `]` in the first position is a literal, not the end of the set.
    first = True
    while j < len(pattern):
        if pattern[j] == "]" and not first:
            j = j + 1
            break
        first = False
        if (
            j + 2 < len(pattern)
            and pattern[j + 1] == "-"
            and pattern[j + 2] != "]"
        ):
            low = pattern[j]
            high = pattern[j + 2]
            if low <= name[i] <= high:
                matched = True
            j = j + 3
            continue
        if pattern[j] == name[i]:
            matched = True
        j = j + 1
    else:
        return None
    if negate:
        matched = not matched
    return j, matched


def _match(name, pattern):
    """Whether `pattern` matches `name` in full."""
    i = 0
    j = 0
    star_j = -1
    star_i = 0
    while i < len(name):
        if j < len(pattern):
            ch = pattern[j]
            if ch == "*":
                # Remember the star and try the shortest match first; on a
                # mismatch, come back and consume one more character.
                star_j = j
                star_i = i
                j = j + 1
                continue
            if ch == "?":
                i = i + 1
                j = j + 1
                continue
            if ch == "[":
                result = _match_charset(name, i, pattern, j)
                if result is not None:
                    j, ok = result
                    if ok:
                        i = i + 1
                        continue
                    if star_j >= 0:
                        star_i = star_i + 1
                        i = star_i
                        j = star_j + 1
                        continue
                    return False
            if ch == name[i]:
                i = i + 1
                j = j + 1
                continue
        if star_j >= 0:
            star_i = star_i + 1
            i = star_i
            j = star_j + 1
            continue
        return False
    while j < len(pattern) and pattern[j] == "*":
        j = j + 1
    return j == len(pattern)


def fnmatchcase(name, pattern):
    """Whether `name` matches `pattern`, comparing case-sensitively."""
    return _match(name, pattern)


def fnmatch(name, pattern):
    """Whether `name` matches `pattern`, normalising case the way the OS does."""
    import os

    return _match(os.path.normcase(name), os.path.normcase(pattern))


def filter(names, pattern):
    """The names that match `pattern`, in their original order."""
    return [name for name in names if fnmatch(name, pattern)]


def translate(pattern):
    """A regular expression equivalent to `pattern`.

    The result is anchored and uses `(?s:)` so a newline is an ordinary
    character, which is what a filename comparison needs.
    """
    out = ["(?s:"]
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "*":
            out.append(".*")
        elif ch == "?":
            out.append(".")
        elif ch == "[":
            j = i + 1
            negate = False
            if j < len(pattern) and pattern[j] in "!^":
                negate = True
                j = j + 1
            body = []
            first = True
            while j < len(pattern) and (pattern[j] != "]" or first):
                first = False
                c = pattern[j]
                if c in "\[]^":
                    body.append("\\" + c)
                else:
                    body.append(c)
                j = j + 1
            if j >= len(pattern):
                # An unterminated set is a literal bracket.
                out.append("\[")
                i = i + 1
                continue
            if negate:
                out.append("[^" + "".join(body) + "]")
            elif not body:
                out.append("\[\]")
            else:
                out.append("[" + "".join(body) + "]")
            i = j
        else:
            if ch in ".^$+{}()|\\":
                out.append("\\" + ch)
            else:
                out.append(ch)
        i = i + 1
    out.append(")\z")
    return "".join(out)
