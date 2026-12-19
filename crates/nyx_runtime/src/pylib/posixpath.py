
sep = "/"
altsep = None
curdir = "."
pardir = ".."
extsep = "."


def join(*parts):
    out = ""
    for part in parts:
        part = str(part)
        if part.startswith("/"):
            out = part
        elif out == "" or out.endswith("/"):
            out = out + part
        else:
            out = out + "/" + part
    return out


def split(p):
    p = str(p)
    i = p.rfind("/")
    if i < 0:
        return ("", p)
    return (p[:i + 1].rstrip("/") if i else "/", p[i + 1:])


def dirname(p):
    return split(p)[0]


def basename(p):
    return split(p)[1]


def splitext(p):
    p = str(p)
    head = basename(p)
    i = head.rfind(".")
    if i <= 0:
        return (p, "")
    return (p[:len(p) - len(head) + i], head[i:])


def isabs(p):
    return str(p).startswith("/")


def normpath(p):
    p = str(p)
    if p == "":
        return "."
    absolute = p.startswith("/")
    out = []
    for part in p.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            if out and out[-1] != "..":
                out.pop()
            elif not absolute:
                out.append(part)
        else:
            out.append(part)
    text = "/".join(out)
    if absolute:
        # Two leading slashes are meaningful to POSIX and are kept, which is the
        # one case where `normpath` does not collapse them.
        return ("//" if p.startswith("//") and not p.startswith("///") else "/") + text
    return text if text else "."


def exists(p):
    return False


def commonprefix(paths):
    if not paths:
        return ""
    first = str(paths[0])
    limit = len(first)
    for other in paths[1:]:
        other = str(other)
        i = 0
        while i < limit and i < len(other) and first[i] == other[i]:
            i += 1
        limit = i
    return first[:limit]
