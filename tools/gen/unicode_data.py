"""Generate `crates/nyx_runtime/src/unicode_data.rs` from CPython's tables.

The `unicodedata` module is written in NYXO source; this produces the data half
of it, so the module can answer about the Unicode database without the runtime
linking a database of its own.

Every table is either run-encoded over all code points (compact when
neighbours tend to share a value) or a pool of only the code points that have a
value, with the values beside them in the same order and a binary search over
the points for a lookup.

Usage: python tools/gen/unicode_data.py [--check]
"""

import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "crates", "nyx_runtime", "src", "unicode_data.in")
# The properties `str` itself needs, which are answered in Rust because they
# run once per character of every `repr`. They are ranges rather than the
# run-encoded tables above because a Rust table cannot be parsed lazily.
#
# `cargo fmt` follows `mod` declarations into generated files and adds a
# trailing blank line, so run this generator last and re-check after formatting.
OUT_RS = os.path.join(ROOT, "crates", "nyx_runtime", "src", "unicode_ranges.rs")
# The published UCD files `lookup` needs beyond the character names CPython
# exposes. Vendored rather than fetched so the generated file is reproducible.
UCD = os.path.join(ROOT, "tools", "gen", "ucd")
CHUNK_SIZE = 256 * 1024

# Whether CPython's category is `Cs`. Its `str` can hold a lone surrogate and
# this tier's cannot, so those slots hold the unassigned defaults and the NYXO
# side never reads them.
SURROGATES = range(0xD800, 0xE000)
EAW = ["F", "H", "W", "Na", "N", "A"]


def q(text):
    """A NYXO source string literal, quoted and escaped."""
    assert isinstance(text, str), repr(text)
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def chunked(values, per_line):
    for i in range(0, len(values), per_line):
        yield values[i : i + per_line]


def nyx_table(name, rows):
    """An array of already-rendered source, one line per group."""
    out = [f"{name} = ["]
    for group in chunked(rows, 12):
        out.append("    " + ", ".join(group) + ",")
    out.append("]")
    return out


def num_table(name, values):
    return nyx_table(name, [str(v) for v in values])


def str_table(name, values):
    return nyx_table(name, [q(v) for v in values])


def digit_table(name, values):
    """A table of run values as big decimal numbers, one group per line."""
    out = [f"{name} = ["]
    for group in chunked([str(v) for v in values], 24):
        out.append("    " + ", ".join(group) + ",")
    out.append("]")
    return out


def runs(values):
    """The start of each run of equal values, and the run's value."""
    starts, codes = [], []
    last = None
    for cp, value in enumerate(values):
        if value != last:
            starts.append(cp)
            codes.append(value)
            last = value
    return starts, codes


def truth_ranges(chars, predicate):
    """The inclusive ranges over all code points where `predicate` holds."""
    ranges, start = [], None
    for cp, ch in enumerate(chars):
        if predicate(ch):
            if start is None:
                start = cp
        elif start is not None:
            ranges.append((start, cp - 1))
            start = None
    if start is not None:
        ranges.append((start, len(chars) - 1))
    return ranges


def rust_ranges(name, doc, ranges):
    """A Rust table of inclusive code point ranges as one line each."""
    out = [f"/// {doc}", f"pub static {name}: &[(u32, u32)] = &["]
    out += [f"    (0x{lo:04X}, 0x{hi:04X})," for lo, hi in ranges]
    out.append("];")
    return out


def name_index(names):
    """Each name as indices into an alphabet of the words all names use.

    Names repeat heavily (`LATIN SMALL LETTER ...`, `BOX DRAWINGS ...`), so an
    index per word is far smaller than the word itself: 127,000 words cover
    every name at 1-2 characters each, where the names themselves need 3.9
    million characters. An index is written in base ten and the indices are
    joined by a space, which no word holds.
    """
    words = sorted({w for n in names for w in n.split(" ")})
    if "" in words:
        # A few names end in a space; the empty word is the empty string, which
        # is only ever the last word of a name.
        pass
    order = {w: i for i, w in enumerate(words)}
    return words, [" ".join(str(order[w]) for w in n.split(" ")) for n in names]


def extra_names():
    """The names a lookup resolves that are not a character's own name.

    `unicodedata.lookup` also accepts the formal name aliases and the named
    character sequences. Neither is the `name()` of a code point -- an alias
    such as `BYTE ORDER MARK` is a second name for U+FEFF, and a named sequence
    such as `KEYCAP DIGIT ONE` stands for three code points -- so both are read
    from the files the Unicode Consortium publishes and checked against
    CPython, which is the authority for what the lookup accepts.
    """
    found = {}
    with open(os.path.join(UCD, "NameAliases-16.0.0.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            code, alias, _kind = line.split(";")
            found[alias] = [int(code, 16)]
    with open(os.path.join(UCD, "NamedSequences-16.0.0.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, codes = line.split(";")
            found[name.strip()] = [int(c, 16) for c in codes.split()]
    # CPython is the reference: every one of these must resolve to exactly the
    # code points the files give, and the files are the only extra names it
    # accepts beyond a character's own name.
    for name, codes in found.items():
        try:
            got = unicodedata.lookup(name)
        except KeyError:
            raise SystemExit(f"the lookup data names {name!r}, CPython does not")
        if [ord(c) for c in got] != codes:
            raise SystemExit(f"the lookup data disagrees with CPython on {name!r}")
    return found


def main():
    version = unicodedata.unidata_version
    chars = [chr(cp) for cp in range(0x110000)]

    def category(ch):
        return "Cs" if ord(ch) in SURROGATES else unicodedata.category(ch)

    cats = sorted({category(ch) for ch in chars})
    cat_index = {c: i for i, c in enumerate(cats)}
    cat_code = [cat_index[category(ch)] for ch in chars]

    bidi_names = sorted(
        {
            unicodedata.bidirectional(chars[cp])
            for cp in range(0x110000)
            if cp not in SURROGATES
        }
        | {"L"}
    )
    bidi_index = {b: i for i, b in enumerate(bidi_names)}

    bidi, ccc, mirrored, eaw, dec, dig, num = [], [], [], [], [], [], []
    for cp, ch in enumerate(chars):
        if cp in SURROGATES:
            bidi.append(-1)
            ccc.append(0)
            mirrored.append(0)
            eaw.append(4)
            dec.append(-1)
            dig.append(-1)
            num.append(None)
            continue
        b = unicodedata.bidirectional(ch)
        bidi.append(-1 if b == "" else bidi_index[b])
        ccc.append(unicodedata.combining(ch))
        mirrored.append(unicodedata.mirrored(ch))
        e = unicodedata.east_asian_width(ch)
        if e == "F" and unicodedata.category(ch) == "Cn":
            # `unicodedata` reports an unassigned ideograph as `F` while its
            # EastAsianWidth.txt line is `W`: the C accessor maps the table's
            # default to `N` and any non-ASCII output back to `F`. Every other
            # value is the file's rule, `A` (ambiguous) included.
            e = "N"
        eaw.append(EAW.index(e))
        try:
            dec.append(unicodedata.decimal(ch))
        except ValueError:
            dec.append(-1)
        try:
            dig.append(unicodedata.digit(ch))
        except ValueError:
            dig.append(-1)
        try:
            num.append(unicodedata.numeric(ch))
        except ValueError:
            num.append(None)

    name_cps, name_values = [], []
    for cp, ch in enumerate(chars):
        if cp in SURROGATES:
            continue
        try:
            n = unicodedata.name(ch)
        except ValueError:
            continue
        name_cps.append(cp)
        name_values.append(n)

    decomp_cps, decomp_values = [], []
    pairs = {}
    for cp, ch in enumerate(chars):
        if cp in SURROGATES:
            continue
        d = unicodedata.decomposition(ch)
        if not d:
            continue
        decomp_cps.append(cp)
        decomp_values.append(d)
        if not d.startswith("<"):
            parts = d.split(" ")
            # A character in the composition exclusions is never put back
            # together -- as a singleton, as a non-starter pair, or for one of
            # the script-specific exclusions -- and CPython reports exactly
            # which, by leaving such a character unchanged under NFC.
            if (
                len(parts) == 2
                and unicodedata.normalize("NFC", ch) == ch
                and unicodedata.combining(chr(int(parts[0], 16))) == 0
            ):
                pairs[chr(int(parts[0], 16)) + chr(int(parts[1], 16))] = ch

    cat_starts, cat_codes = runs(cat_code)
    ccc_starts, ccc_codes = runs(ccc)
    mir_starts, mir_codes = runs(mirrored)
    eaw_starts, eaw_codes = runs(eaw)
    bidi_starts, bidi_codes = runs(bidi)

    tables = [f"unidata_version = {q(version)}"]
    tables += ["", "# The general category: runs of one code, and the codes in use."]
    tables += str_table("_CAT_NAMES", cats)
    tables += num_table("_CAT_STARTS", cat_starts)
    tables += num_table("_CAT_CODE", cat_codes)
    tables += ["", "# The bidirectional class, as runs."]
    tables += str_table("_BIDI_NAMES", bidi_names)
    tables += num_table("_BIDI_STARTS", bidi_starts)
    tables += digit_table("_BIDI_CODE", bidi_codes)
    tables += ["", "# The canonical combining class, as runs."]
    tables += num_table("_CCC_STARTS", ccc_starts)
    tables += num_table("_CCC", ccc_codes)
    tables += ["", "# Mirrored characters, as runs."]
    tables += num_table("_MIRRORED_STARTS", mir_starts)
    tables += num_table("_MIRRORED", mir_codes)
    tables += ["", "# East Asian width, as runs indexing `EAW`."]
    tables += str_table("EAW", ["F", "H", "W", "Na", "N", "A"])
    tables += num_table("_EAW_STARTS", eaw_starts)
    tables += num_table("_EAW_CODE", eaw_codes)

    for name, what, values, missing in (
        ("_DEC", "decimal", dec, -1),
        ("_DIG", "digit", dig, -1),
        ("_NUM", "numeric", num, None),
    ):
        members = [(cp, v) for cp, v in enumerate(values) if v != missing]
        tables += ["", f"# The code points with a {what} value, and each value."]
        tables += num_table(f"{name}_CHARS", [cp for cp, _ in members])
        if name == "_NUM":
            # A count with no value is `None`, and the rest are floats.
            rendered = [
                "None" if v is None else repr(float(v)) for _, v in members
            ]
        else:
            rendered = [str(v) for _, v in members]
        tables += nyx_table(name, rendered)

    tables += ["", "# Every character with a name and its name, in code point order."]
    tables += num_table("_NAMES_CHARS", name_cps)
    words, name_indices = name_index(name_values)
    tables += ["", "# The words names are built from, and each name as word indices."]
    tables += str_table("_NAME_WORDS", words)
    tables += str_table("_NAMES", name_indices)
    # The names in name order, as ranks into `_NAMES`: `lookup` binary searches
    # this instead of rescanning every name.
    order = sorted(range(len(name_values)), key=lambda i: name_values[i])
    tables += ["", "# The names sorted by name, as ranks into `_NAMES`."]
    tables += num_table("_NAME_ORDER", order)

    extras = extra_names()
    extra_sorted = sorted(extras)
    flat, starts = [], []
    for name in extra_sorted:
        starts.append(len(flat))
        flat.extend(extras[name])
    starts.append(len(flat))
    tables += ["", "# The aliases and named sequences a lookup accepts, sorted by name."]
    tables += str_table("_EXTRA_NAMES", extra_sorted)
    tables += num_table("_EXTRA_STARTS", starts)
    tables += num_table("_EXTRA_CODES", flat)

    tables += ["", "# The characters with a decomposition, and each decomposition."]
    tables += num_table("_DECOMP_CHARS", decomp_cps)
    tables += str_table("_DECOMP", decomp_values)
    tables += [
        "",
        "# The canonical pairs that compose, so a form can be put back together.",
        "_COMPOSE = {",
    ]
    tables += [f"    {q(k)}:{q(v)}," for k, v in sorted(pairs.items())]
    tables.append("}")

    page = [
        "//! Generated by `tools/gen/unicode_data.py` - do not edit by hand.",
        f"//! Source: CPython {sys.version.split()[0]}, Unicode {version}.",
        "//!",
        "//! The tables of the NYXO-written `unicodedata` module, one statement per",
        "//! table. A property is either run-encoded over every code point, when",
        "//! neighbours tend to share a value, or a pool of only the code points that",
        "//! have one, with the values beside them in the same order.",
        "//!",
        "//! `crate::unicode` includes this file and parses it a few tables at a time,",
        "//! which is why every statement starts at the beginning of its line and why",
        "//! its arrays put both brackets on their own lines: that is all it takes",
        "//! to find where one table ends and the next begins.",
        "",
        "# `unicodedata`, the Unicode character database.",
    ]
    marked = []
    for line in tables:
        stripped = line.strip()
        head = stripped.split(" ", 1)[0] if " = " in stripped else ""
        if head and head.isidentifier() and not stripped.startswith("#"):
            marked.append(f"    # {head}")
        marked.append(line if not stripped else ("    " + line))
    page += marked
    page.append("")

    text = "\n".join(page) + "\n"

    # The Rust-side properties. `str.isprintable` and `repr` escape non-printable
    # characters, and they run per character over every string, so they cannot
    # go through the NYXO tables above.
    printable_of = lambda ch: ch.isprintable()
    rs_page = [
        "//! Generated by `tools/gen/unicode_data.py` - do not edit by hand.",
        f"//! Source: CPython {sys.version.split()[0]}, Unicode {version}.",
        "//!",
        "//! The Unicode properties `str` itself needs, as inclusive code point",
        "//! ranges. `repr` escapes exactly the characters `isprintable` rejects, so",
        "//! one table answers both and they cannot drift apart.",
        "",
    ]
    nonprintable = truth_ranges(chars, lambda ch: not printable_of(ch))
    rs_page += rust_ranges(
        "NON_PRINTABLE",
        "The code points CPython's `str.isprintable` rejects, as inclusive\n/// ranges. A space is printable; every other `Zs`, and every `Cc`, `Cf`,\n/// `Cs`, `Co`, `Cn`, `Zl` and `Zp`, is not.",
        nonprintable,
    )
    rs_page.append("")
    rs_text = "\n".join(rs_page) + "\n"

    if "--check" in sys.argv:
        stale = False
        for path, expected in ((OUT, text), (OUT_RS, rs_text)):
            try:
                current = open(path, encoding="utf-8").read()
            except OSError:
                current = ""
            if current != expected:
                print(f"{path} is out of date; run tools/gen/unicode_data.py")
                stale = True
        if stale:
            return 1
        print(f"{OUT} is up to date")
        print(f"{OUT_RS} is up to date")
        return 0

    with open(OUT, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    print(f"wrote {OUT} ({len(text)} bytes, {len([l for l in tables if l.startswith('_')])} names)")
    with open(OUT_RS, "w", encoding="utf-8", newline="") as handle:
        handle.write(rs_text)
    print(f"wrote {OUT_RS} ({len(rs_text)} bytes, {len(nonprintable)} ranges)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
