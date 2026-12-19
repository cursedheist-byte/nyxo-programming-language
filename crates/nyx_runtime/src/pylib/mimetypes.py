"""Guess a file's media type from its name.

guess_type looks at the extension and, when present, the compression suffix, so
report.txt.gz yields ('text/plain', 'gzip'). guess_extension goes the other
way. The tables cover the types a program is likely to meet rather than the
whole IANA registry.
"""

import os

# The extension-to-type table. A leading dot is part of the key, because that is
# how the lookup is written.
types_map = {
    ".txt": "text/plain",
    ".text": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".csv": "text/csv",
    ".xml": "text/xml",
    ".json": "application/json",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".py": "text/x-python",
    ".c": "text/x-csrc",
    ".h": "text/x-chdr",
    ".md": "text/markdown",
    ".rtf": "application/rtf",
    ".pdf": "application/pdf",
    ".zip": "application/zip",
    ".gz": "application/gzip",
    ".tar": "application/x-tar",
    ".bz2": "application/x-bzip2",
    ".xz": "application/x-xz",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".ico": "image/vnd.microsoft.icon",
    ".mp3": "audio/mpeg",
    ".wav": "audio/x-wav",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".exe": "application/x-msdownload",
    ".bin": "application/octet-stream",
}

# The strict subset is for types the registry defines unambiguously; this runtime
# does not distinguish the two, so they are the same table.
types_map_inv = {}
for _ext in types_map:
    _type = types_map[_ext]
    if _type not in types_map_inv:
        types_map_inv[_type] = []
    types_map_inv[_type].append(_ext)
del _ext, _type

# Compression suffixes, which guess_type reports separately from the type.
encodings_map = {
    ".gz": "gzip",
    ".Z": "compress",
    ".bz2": "bzip2",
    ".xz": "xz",
    ".br": "br",
}

suffix_map = {
    ".tgz": ".tar.gz",
    ".taz": ".tar.gz",
    ".tbz2": ".tar.bz2",
    ".txz": ".tar.xz",
}

common_types = ["text/plain", "text/html", "application/octet-stream"]

# The tables a caller may extend. guess_type consults them in order, so a type
# added later wins over one that was built in.
inited = True


def guess_type(url, strict=True):
    """The (type, encoding) a file named url suggests.

    Either member may be None when the name carries no information. A known
    compressed suffix becomes the encoding and the name is retried without it,
    so a.css.gz is CSS that happens to be gzipped.
    """
    base = os.path.basename(str(url).split("?")[0].split("#")[0])
    root, ext = os.path.splitext(base)
    ext = ext.lower()
    if ext in suffix_map:
        base = root + suffix_map[ext]
        root, ext = os.path.splitext(base)
        ext = ext.lower()
    encoding = None
    if ext in encodings_map:
        encoding = encodings_map[ext]
        base = root
        root, ext = os.path.splitext(base)
        ext = ext.lower()
    mime = types_map.get(ext)
    return (mime, encoding)


def guess_extension(type, strict=True):
    """The first extension suggested for type, or None."""
    extensions = guess_all_extensions(type, strict)
    if not extensions:
        return None
    return extensions[0]


def guess_all_extensions(type, strict=True):
    """Every extension suggested for type, most likely first."""
    return list(types_map_inv.get(type, []))


def add_type(type, ext, strict=True):
    """Suggest ext for type in later guesses."""
    if not ext.startswith("."):
        ext = "." + ext
    types_map[ext] = type
    if type not in types_map_inv:
        types_map_inv[type] = []
    if ext not in types_map_inv[type]:
        types_map_inv[type].append(ext)


def init(files=None):
    """Populate the tables, which this runtime already does at import."""
    return None


def read_mime_types(file):
    """Read a mime.types file, returning the extension map it defines."""
    result = {}
    handle = open(file, "r")
    try:
        for line in handle.read().split("\n"):
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            mime = parts[0]
            for ext in parts[1:]:
                if not ext.startswith("."):
                    ext = "." + ext
                result[ext] = mime
    finally:
        handle.close()
    return result


def add_type_alias(*args):
    return None


# The maps a caller may patch directly, under the names CPython exposes.
encodings_map = encodings_map
