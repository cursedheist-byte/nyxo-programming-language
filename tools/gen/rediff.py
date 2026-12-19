#!/usr/bin/env python3
"""Differential test of NYXO's `re` against CPython 3.14.7.

`re.sub`, `re.subn` and `re.split` each have a `count`/`maxsplit` argument with
one unusual convention (negative means none, zero means unlimited) and both the
module-level and the compiled-pattern spellings, so both are covered here, along
with callable replacements, empty matches and captured groups.

    python tools/gen/rediff.py

Exits non-zero when a difference is found.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NYXO = Path(os.environ.get("NYXO", "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"))

PATTERNS = [
    ",",
    r"\s+",
    r"(,)",
    r"(\w+)",
    r"x*",
    r"",
    r"",
    r"a",
    r"a|b",
    r".",
    r".|",
    r"ab*",
    r"[0-9]+",
    r"(?P<num>[0-9]+)",
    r"^",
    r"$",
    r"\b",
    r"(a)(b)?",
    r"(?:x)(y)",
]

SUBJECTS = [
    "",
    "a",
    "aaa",
    "abc",
    "axbxc",
    "a,b,c,d",
    "a b  c   d",
    "one 1 two 22 three 333",
    "xxaxxbxx",
    "hello world",
    "no matches here",
    ",,,,",
    "  leading and trailing  ",
]

COUNTS = [-2, -1, 0, 1, 2, 3, 10]

REPLS = ["-", "", "[\\1]", "\\\\", "x\\gy" if False else "|"]


def cases():
    out = []
    for pat in PATTERNS:
        for subj in SUBJECTS:
            p, s = repr(pat), repr(subj)

            # ---- sub / subn, module level -------------------------------
            for repl in REPLS:
                r = repr(repl)
                for n in COUNTS:
                    out.append(
                        (
                            "re.sub(%s, %s, %s, %d)" % (p, r, s, n),
                            "print(repr(re.sub(%s, %s, %s, %d)))" % (p, r, s, n),
                        )
                    )
                    out.append(
                        (
                            "re.subn(%s, %s, %s, %d)" % (p, r, s, n),
                            "print(repr(re.subn(%s, %s, %s, %d)))" % (p, r, s, n),
                        )
                    )
                    out.append(
                        (
                            "compile.sub(%s, %s, %s, %d)" % (p, r, s, n),
                            "print(repr(re.compile(%s).sub(%s, %s, %d)))"
                            % (p, r, s, n),
                        )
                    )
                # Keyword spellings.
                out.append(
                    (
                        "re.sub(%s, %s, %s, count=%d)" % (p, r, s, 2),
                        "print(repr(re.sub(%s, %s, %s, count=%d)))" % (p, r, s, 2),
                    )
                )
                out.append(
                    (
                        "compile.sub(%s, %s, %s, count=%d)" % (p, r, s, 2),
                        "print(repr(re.compile(%s).sub(%s, %s, count=%d)))"
                        % (p, r, s, 2),
                    )
                )

            # ---- callable replacement ---------------------------------
            for repl in [
                "lambda m: '<%s>' % m.group(0)",
                "lambda m: '[%d]' % m.start()",
                "lambda m: ''",
                "lambda m: m.group(0).upper()",
            ]:
                for n in [0, 1, 2, -1]:
                    out.append(
                        (
                            "re.sub(%s, %s, %s, %d)" % (p, repl, s, n),
                            "print(repr(re.sub(%s, %s, %s, %d)))" % (p, repl, s, n),
                        )
                    )
                    out.append(
                        (
                            "compile.sub(%s, %s, %s, %d)" % (p, repl, s, n),
                            "print(repr(re.compile(%s).sub(%s, %s, %d)))"
                            % (p, repl, s, n),
                        )
                    )
                    out.append(
                        (
                            "compile.subn(%s, %s, %s, %d)" % (p, repl, s, n),
                            "print(repr(re.compile(%s).subn(%s, %s, %d)))"
                            % (p, repl, s, n),
                        )
                    )

            # ---- split -------------------------------------------------
            for n in COUNTS:
                out.append(
                    (
                        "re.split(%s, %s, %d)" % (p, s, n),
                        "print(repr(re.split(%s, %s, %d)))" % (p, s, n),
                    )
                )
                out.append(
                    (
                        "compile.split(%s, %s, %d)" % (p, s, n),
                        "print(repr(re.compile(%s).split(%s, %d)))" % (p, s, n),
                    )
                )
                out.append(
                    (
                        "compile.split(%s, %s, maxsplit=%d)" % (p, s, n),
                        "print(repr(re.compile(%s).split(%s, maxsplit=%d)))"
                        % (p, s, n),
                    )
                )
    # ---- findall / finditer keep their own conventions ----------------
    for pat in PATTERNS:
        for subj in SUBJECTS:
            p, s = repr(pat), repr(subj)
            out.append(
                ("re.findall(%s, %s)" % (p, s),
                 "print(repr(re.findall(%s, %s)))" % (p, s))
            )
            out.append(
                ("spans %s %s" % (p, s),
                 "print([m.span() for m in re.finditer(%s, %s)])" % (p, s))
            )
    return out


SCRATCH = "E:/nyxo-scratch" if Path("E:/").exists() else None


def run_cpython(body, tmpdir):
    """Run `body` under CPython, writing it to a file so the command line fits."""
    path = Path(tmpdir) / "case.py"
    path.write_text("import re\n" + body + "\n", encoding="utf-8", newline="\n")
    out = subprocess.run(
        [sys.executable, "-W", "ignore", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return (out.stdout, out.returncode)


def run_nyxo(body, tmpdir):
    path = Path(tmpdir) / "case.nyx"
    path.write_text("import re\n" + body + "\n", encoding="utf-8", newline="\n")
    out = subprocess.run(
        [str(NYXO), "run", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return (out.stdout, out.returncode)



def main():
    limit = 0
    if len(sys.argv) > 1 and sys.argv[1] == "-n":
        limit = int(sys.argv[2])
    all_cases = cases()
    if limit:
        all_cases = all_cases[:limit]

    # One interpreter start per batch rather than per case: 45,000 process
    # spawns would take hours, and every case is independent.
    BATCH = 300
    failures = 0
    checked = 0
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmpdir:
        for start in range(0, len(all_cases), BATCH):
            batch = all_cases[start : start + BATCH]
            py_lines = []
            nx_lines = []
            for label, body in batch:
                py_lines.append("# " + label)
                py_lines.append(body)
                nx_lines.append("# " + label)
                nx_lines.append(body)
            py_out, py_rc = run_cpython("\n".join(py_lines), tmpdir)
            nx_out, nx_rc = run_nyxo("\n".join(nx_lines), tmpdir)
            checked += len(batch)
            if (py_out, py_rc) != (nx_out, nx_rc):
                # Narrow the batch down to the individual failing cases.
                for label, case_body in batch:
                    po, prc = run_cpython(case_body, tmpdir)
                    no, nrc = run_nyxo(case_body, tmpdir)
                    if (po, prc) != (no, nrc):
                        failures += 1
                        if failures <= 40:
                            print("MISMATCH", label)
                            print("  cpython rc=%d out=%r" % (prc, po))
                            print("  nyxo    rc=%d out=%r" % (nrc, no))
    print("cases: %d differences: %d" % (checked, failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
