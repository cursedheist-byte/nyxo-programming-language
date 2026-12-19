#!/usr/bin/env python3
"""Differential test of NYXO's `html` against CPython 3.14.7.

`html.unescape` is defined by the WHATWG named character reference table and by
the standard's rules for numeric references, so the only honest test is every
entry of that table plus every special case. Each case runs once under CPython
and once under NYXO and any difference is reported.

    python tools/gen/htmldiff.py            # all cases
    python tools/gen/htmldiff.py -n 40      # first 40 cases only

Exits non-zero when a difference is found.
"""

import argparse
import html
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NYXO = Path(os.environ.get("NYXO", "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"))


def generated_cases():
    """Every table entry and every numeric-reference rule, one line each."""
    import html.entities as entities

    cases = []

    # ---- escape -----------------------------------------------------------
    for text in [
        "",
        "plain",
        "<a>",
        "&",
        "&&",
        "<>&",
        '"quoted"',
        "it's",
        "a&b<c>d\"e'f",
        "<script>alert('x & y')</script>",
        "&amp; already escaped",
        "\u00e9\u20ac\U0001F600",
        "line\nbreak\ttab",
    ]:
        cases.append(("html.escape(%r)" % text, "print(html.escape(%r))" % text))
        cases.append(
            ("html.escape(%r, False)" % text, "print(html.escape(%r, False))" % text)
        )

    # ---- every named reference, exactly ------------------------------------
    for name in sorted(entities.html5):
        ref = "&" + name
        cases.append(
            ("unescape(%r)" % ref,
             "print(ascii(html.unescape(%r)))" % ref)
        )

    # ---- HTML 4 tables ----------------------------------------------------
    for name in sorted(entities.name2codepoint):
        cases.append(
            ("html5 has %r" % name,
             "print(ascii(html.entities.html5.get(%r, 'MISSING')))" % name)
        )
    for name in sorted(entities.entitydefs):
        cases.append(
            ("entitydefs[%r]" % name,
             "print(ascii(html.entities.entitydefs[%r]))" % name)
        )
    for code in sorted(entities.codepoint2name):
        cases.append(
            ("codepoint2name[%d]" % code,
             "print(ascii(html.entities.codepoint2name[%d]))" % code)
        )

    # ---- numeric references ------------------------------------------------
    for num in [
        0, 1, 8, 9, 10, 11, 12, 13, 14, 31, 32, 38, 60, 62, 65, 97, 126, 127,
        128, 129, 130, 150, 159, 160, 255, 256, 0x2028, 0x2029, 0xD7FF, 0xD800,
        0xDBFF, 0xDC00, 0xDFFF, 0xE000, 0xFDD0, 0xFDEF, 0xFDF0, 0xFFFD, 0xFFFE,
        0xFFFF, 0x10000, 0x10FFFE, 0x10FFFF, 0x110000, 0x200000, 0x7FFFFFFF,
        0xFFFFFFFF,
    ]:
        for form in ("&#%d;", "&#%d", "&#x%x;", "&#x%x", "&#X%x;", "&#X%x"):
            ref = form % num
            cases.append(
                ("unescape(%r)" % ref,
                 "print(ascii(html.unescape(%r)))" % ref)
            )
        # The Windows-1252 remap only fires for the decimal spelling.
        ref = "&#x%X;" % num
        cases.append(("unescape(%r)" % ref, "print(ascii(html.unescape(%r)))" % ref))

    # ---- longest-prefix matching ------------------------------------------
    for text in [
        "&notit;",
        "&notanentity",
        "&ampx",
        "&amp;x",
        "&notin",
        "&notinx",
        "&CounterClockwiseContourIntegral",
        "&CounterClockwiseContourIntegral;",
        "&CounterClockwiseContourIntegralX;",
        "&AEligx",
        "&A;",
        "&;",
        "& x",
        "&&amp;",
        "&&&",
        "&am&amp;",
        "&am" + "p" * 40,
        "&#",
        "&#;",
        "&#x",
        "&#x;",
        "&#X",
        "&##",
        "&#-1;",
        "&# 65;",
        "&#65 ;",
        "x&y",
        "&",
        "no ampersand at all",
    ]:
        cases.append(
            ("unescape(%r)" % text, "print(ascii(html.unescape(%r)))" % text)
        )

    # ---- table sizes and identity -----------------------------------------
    cases.append(
        ("table sizes",
         "print(len(html.entities.html5), len(html.entities.name2codepoint), "
         "len(html.entities.codepoint2name), len(html.entities.entitydefs))")
    )
    cases.append(
        ("__all__",
         "print(sorted(html.__all__), sorted(html.entities.__all__))")
    )
    cases.append(
        ("html5 keys with ;",
         "print(sum(1 for k in html.entities.html5 if k.endswith(';')))")
    )
    cases.append(
        ("html5 values are str",
         "print(all(isinstance(v, str) for v in html.entities.html5.values()))")
    )
    cases.append(
        ("name2codepoint values are int",
         "print(all(isinstance(v, int) for v in html.entities.name2codepoint.values()))")
    )
    cases.append(
        ("entitydefs matches name2codepoint",
         "print(all(html.entities.entitydefs[k] == chr(v) "
         "for k, v in html.entities.name2codepoint.items()))")
    )
    cases.append(
        ("codepoint2name is the inverse",
         "print(all(html.entities.name2codepoint[k] == c "
         "for c, k in html.entities.codepoint2name.items()))")
    )

    # ---- a whole document round trip --------------------------------------
    doc = (
        '<!DOCTYPE html>\n<html><head><title>A &amp; B</title></head>'
        '<body class="x">\n<p>5 &lt; 6 &notin; 7 &ge; 6</p>\n'
        '<a href="?a=1&amp;b=2">link</a>\n<p>&copy; 2024 &mdash; caf\u00e9</p>\n'
        "</body></html>\n"
    )
    cases.append(("document escape", "print(html.escape(%r))" % doc))
    cases.append(
        ("document round trip",
         "s = %r\nprint(html.unescape(html.escape(s)) == s)" % doc)
    )
    return cases


SCRATCH = "E:/nyxo-scratch" if Path("E:/").exists() else None


def run_cpython(path):
    out = subprocess.run(
        [sys.executable, "-W", "ignore", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return (out.stdout, out.stderr.replace("\r\n", "\n"), out.returncode)


def run_nyxo(code, tmpdir):
    path = Path(tmpdir) / "case.nyx"
    path.write_text(code + "\n", encoding="utf-8", newline="\n")
    out = subprocess.run(
        [str(NYXO), "run", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return (out.stdout, out.stderr.replace("\r\n", "\n"), out.returncode)


MARK = "@@@"


def cpython_batch(cases):
    """One CPython process for every case, each body exec'd in isolation."""
    lines = ["import html", "import html.entities"]
    for i, (_label, body) in enumerate(cases):
        lines.append("print(%r)" % (MARK + str(i),))
        lines.append("try:")
        for line in body.splitlines() or ["pass"]:
            lines.append("    " + line)
        lines.append("except Exception as _e:")
        lines.append("    print('EXC', repr(_e))")
    return "\n".join(lines)


def nyxo_batch(cases):
    """One NYXO process for every case, each body run in a guarded block."""
    lines = ["import html", "import html.entities"]
    for i, (_label, body) in enumerate(cases):
        lines.append("print(%r)" % (MARK + str(i),))
        lines.append("try:")
        for line in body.splitlines() or ["pass"]:
            lines.append("    " + line)
        lines.append("except Exception as _e:")
        lines.append("    print('EXC', repr(_e))")
    return "\n".join(lines)


def split_batch(text, count):
    """Split marked output into one chunk per case."""
    chunks = [""] * count
    current = None
    for line in text.splitlines(keepends=True):
        if line.startswith(MARK):
            try:
                current = int(line[len(MARK):].strip())
            except ValueError:
                current = None
            continue
        if current is not None:
            chunks[current] += line
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--limit", type=int, default=0)
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    cases = generated_cases()
    if args.limit:
        cases = cases[: args.limit]

    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmpdir:
        py_path = Path(tmpdir) / "batch.py"
        py_path.write_text(cpython_batch(cases), encoding="utf-8", newline="\n")
        nx_path = Path(tmpdir) / "batch.nyx"
        nx_path.write_text(nyxo_batch(cases), encoding="utf-8", newline="\n")
        py_out, py_err, py_rc = run_cpython(py_path)
        nx_out, nx_err, nx_rc = run_nyxo(nx_path.read_text(encoding="utf-8"), tmpdir)

    py_chunks = split_batch(py_out, len(cases))
    nx_chunks = split_batch(nx_out, len(cases))

    failures = 0
    for i, (label, _body) in enumerate(cases):
        if py_chunks[i] != nx_chunks[i]:
            failures += 1
            print("MISMATCH", label)
            print("  cpython %r" % py_chunks[i])
            print("  nyxo    %r" % nx_chunks[i])

    if py_rc != 0 or nx_rc != 0:
        print("cpython rc=%d err=%r" % (py_rc, py_err[-400:]))
        print("nyxo    rc=%d err=%r" % (nx_rc, nx_err[-400:]))

    print("cases: %d differences: %d" % (len(cases), failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
