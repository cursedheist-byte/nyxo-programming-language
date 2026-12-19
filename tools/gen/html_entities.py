#!/usr/bin/env python3
"""Generate NYXO source for `html.entities` from CPython's own tables.

The HTML5 named character reference table is 2,231 entries and changes whenever
the WHATWG updates the standard, so it is not hand-written: this script reads
`html.entities` from a reference CPython and serialises it into NYXO source.

    python tools/gen/html_entities.py .tmp/html/entities.nyx
"""

import html.entities as entities
import sys
from pathlib import Path


def nyx_str(text):
    """A NYXO string literal for `text`, using only escapes NYXO supports."""
    out = ['"']
    for ch in text:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 0x20 <= code < 0x7F:
            out.append(ch)
        elif code <= 0xFF:
            out.append("\\x%02x" % code)
        elif code <= 0xFFFF:
            out.append("\\u%04x" % code)
        else:
            out.append("\\U%08x" % code)
    out.append('"')
    return "".join(out)


def wrap(items, indent="    ", per_line=4):
    """Emit `key: value,` pairs, several to a line."""
    lines = []
    for i in range(0, len(items), per_line):
        chunk = items[i : i + per_line]
        lines.append(indent + " ".join(chunk))
    return "\n".join(lines)


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".tmp/html/entities.nyx")
    target.parent.mkdir(parents=True, exist_ok=True)

    parts = [
        '"""HTML character entity references.',
        "",
        "`html5` is the WHATWG named character reference table, which is the one",
        "`html.unescape` uses. `name2codepoint`, `codepoint2name` and `entitydefs`",
        "are the smaller HTML 4 tables kept for compatibility, and they are",
        "generated from the same reference implementation rather than written out.",
        '"""',
        "",
        "__all__ = [",
        '    "html5",',
        '    "name2codepoint",',
        '    "codepoint2name",',
        '    "entitydefs",',
        "]",
        "",
        "# Named character references, keyed both with and without the trailing",
        "# semicolon where the standard allows both.",
        "html5 = {",
    ]
    pairs = [f"{nyx_str(k)}: {nyx_str(v)}," for k, v in sorted(entities.html5.items())]
    parts.append(wrap(pairs))
    parts.append("}")
    parts.append("")

    parts.append("# HTML 4 entity name to code point.")
    parts.append("name2codepoint = {")
    pairs = [f"{nyx_str(k)}: {v}," for k, v in sorted(entities.name2codepoint.items())]
    parts.append(wrap(pairs))
    parts.append("}")
    parts.append("")

    parts.append("# The inverse mapping, for the few entities HTML 4 names.")
    parts.append("codepoint2name = {")
    pairs = [f"{k}: {nyx_str(v)}," for k, v in sorted(entities.codepoint2name.items())]
    parts.append(wrap(pairs))
    parts.append("}")
    parts.append("")

    parts.append("# HTML 4 entity name to the character it stands for.")
    parts.append("entitydefs = {")
    pairs = [f"{nyx_str(k)}: {nyx_str(v)}," for k, v in sorted(entities.entitydefs.items())]
    parts.append(wrap(pairs))
    parts.append("}")

    source = "\n".join(parts) + "\n"
    target.write_text(source, encoding="utf-8", newline="\n")
    print(
        f"wrote {target} ({len(source)} chars): "
        f"html5={len(entities.html5)} name2codepoint={len(entities.name2codepoint)} "
        f"codepoint2name={len(entities.codepoint2name)} entitydefs={len(entities.entitydefs)}"
    )


if __name__ == "__main__":
    main()
