"""`glob`, matching path names against a shell-style pattern.

The pattern is split on the separator and matched one component at a time, so a
wildcard never crosses a directory boundary. `*`, `?` and a `[...]` class are
supported in a component, and a `**` component matches any number of levels,
which is the one case that does descend.
"""

import os


def _match_component(name, pattern):
    """Whether one path component matches a component pattern."""
    # A pattern with no wildcard is compared directly, which is both faster and
    # the exact rule CPython applies.
    if "*" not in pattern and "?" not in pattern and "[" not in pattern:
        return name == pattern
    return _match_here(name, 0, pattern, 0)


def _match_here(name, ni, pattern, pi):
    """A backtracking match of `pattern[pi:]` against `name[ni:]`."""
    while pi < len(pattern):
        ch = pattern[pi]
        if ch == "*":
            # A run of stars is one star; try every split point.
            while pi < len(pattern) and pattern[pi] == "*":
                pi += 1
            if pi == len(pattern):
                return True
            for k in range(ni, len(name) + 1):
                if _match_here(name, k, pattern, pi):
                    return True
            return False
        if ni >= len(name):
            return False
        if ch == "?":
            ni += 1
            pi += 1
            continue
        if ch == "[":
            end = pattern.find("]", pi + 1)
            if end < 0:
                # An unclosed class is a literal `[`.
                if name[ni] != "[":
                    return False
                ni += 1
                pi += 1
                continue
            body = pattern[pi + 1:end]
            negate = body.startswith("!")
            if negate:
                body = body[1:]
            hit = False
            i = 0
            while i < len(body):
                if i + 2 < len(body) and body[i + 1] == "-":
                    if body[i] <= name[ni] <= body[i + 2]:
                        hit = True
                    i += 3
                else:
                    if body[i] == name[ni]:
                        hit = True
                    i += 1
            if hit == negate:
                return False
            ni += 1
            pi = end + 1
            continue
        if name[ni] != ch:
            return False
        ni += 1
        pi += 1
    return ni == len(name)


def _has_magic(text):
    return "*" in text or "?" in text or "[" in text


def _split(text):
    """The components of a path, dropping a trailing separator."""
    out = []
    for part in text.replace(os.sep, "/").split("/"):
        if part != "":
            out.append(part)
    return out


def _walk(base, parts, index):
    """Every path under `base` matching `parts[index:]`."""
    if index == len(parts):
        return [base] if base != "" else []
    part = parts[index]
    out = []
    if part == "**":
        # `**` matches zero or more directories, so the rest of the pattern is
        # tried at this level and at every directory below it.
        for hit in _walk(base, parts, index + 1):
            out.append(hit)
        for name in _children(base):
            child = os.path.join(base, name) if base != "" else name
            if os.path.isdir(child):
                for hit in _walk(child, parts, index):
                    out.append(hit)
        return out
    if not _has_magic(part):
        child = os.path.join(base, part) if base != "" else part
        if os.path.exists(child):
            for hit in _walk(child, parts, index + 1):
                out.append(hit)
        return out
    for name in _children(base):
        if _match_component(name, part):
            child = os.path.join(base, name) if base != "" else name
            for hit in _walk(child, parts, index + 1):
                out.append(hit)
    return out


def _children(base):
    """The entries of a directory, or nothing when it cannot be read."""
    try:
        return os.listdir(base if base != "" else ".")
    except OSError:
        return []


def glob(pathname, root_dir=None, dir_fd=None, recursive=False, include_hidden=False):
    """Every path matching `pathname`, in the order the directories list them."""
    if root_dir is not None:
        pathname = os.path.join(root_dir, pathname)
    parts = _split(pathname)
    if not parts:
        return []
    # An absolute pattern starts at a root the walk cannot climb above, so that
    # root is the base and the remaining components are matched under it.
    base = ""
    rest = parts
    if pathname.startswith(os.sep) or pathname.startswith("/"):
        base = os.sep
    elif len(pathname) > 1 and pathname[1] == ":":
        # A drive-relative pattern begins at the drive's root, so the drive
        # keeps its separator instead of becoming a bare `C:` prefix.
        base = parts[0] + os.sep
        rest = parts[1:]
    if "**" in rest and not recursive:
        # Without `recursive`, `**` behaves as a single `*`.
        rest = [("*" if p == "**" else p) for p in rest]
    out = _walk(base, rest, 0)
    if not include_hidden:
        out = [p for p in out if not _hidden(p)]
    out.sort()
    return out


def _hidden(path):
    for part in _split(path):
        if part.startswith(".") and part not in (".", ".."):
            return True
    return False


def iglob(pathname, recursive=False, include_hidden=False):
    """The same matches, as an iterator."""
    return iter(glob(pathname, recursive=recursive, include_hidden=include_hidden))


def escape(pathname):
    """Escape the wildcard characters so `pathname` matches only itself."""
    out = ""
    for ch in pathname:
        if ch in "*?[":
            out += "[" + ch + "]"
        else:
            out += ch
    return out


def has_magic(text):
    """Whether `text` contains a wildcard."""
    return _has_magic(text)
