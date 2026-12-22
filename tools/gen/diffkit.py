#!/usr/bin/env python3
"""Shared plumbing for the module differential suites.

Each suite owns a list of probe *expressions* and names the modules its
prologue imports. This file turns that list into one program, runs it through
CPython and through NYXO, and compares the two line by line.

A probe is embedded as an expression inside `print(...)`, so it must be an
expression and not a statement. Probes are never passed to `eval`: the NYXO
runtime has no `eval`/`exec`/`compile`, so each probe is compiled as part of
the program itself and wrapped in its own `try`.

A probe that raises prints `EXC <type name>`. Exception *messages* are a
recorded deviation in this runtime — the wording of a `TypeError` raised by a
built-in is not always the sentence CPython composes — so the harness compares
the exception type and not its text. Every value is compared through `repr`,
so bytes, containers, floats and NUL characters compare exactly.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = os.environ.get(
    "NYXO", "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"
)
TMP = os.environ.get("NYXO_TMP", "E:/nyxo-scratch")

PROGRAM = """\
{imports}
{prelude}
{probes}"""

# One probe: print its index and the value, or the exception type it raised.
PROBE = """\
try:
    print({i}, repr({expr}))
except BaseException as _exc:
    print({i}, "EXC " + type(_exc).__name__)
"""


def _program(imports, cases, prelude=""):
    probes = "".join(PROBE.format(i=i, expr=c) for i, c in enumerate(cases))
    return PROGRAM.format(imports=imports, prelude=prelude, probes=probes)


def _run(command, path, code):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(code)
    try:
        done = subprocess.run(
            command + [path], capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        return None, "timed out"
    if done.returncode != 0:
        return None, (done.stdout + done.stderr).strip()
    return done.stdout, done.stderr


def _parse(text):
    """Map case index to its printed value."""
    out = {}
    for line in text.replace("\r\n", "\n").splitlines():
        head, _, tail = line.partition(" ")
        if head.isdigit():
            out[int(head)] = tail
    return out


def run(name, imports, cases, prelude="", verbose=False):
    """Compare `cases` under CPython and NYXO; return the number of mismatches."""
    code = _program(imports, cases, prelude)
    # The file names must not collide with a module under test: a program
    # saved as `base64.py` would `import base64` itself.
    stem = "probe_" + name.replace(".", "_")
    cpy, cpy_err = _run(
        [sys.executable], os.path.join(TMP, "diff_cpython", stem + ".py"), code
    )
    nyx, nyx_err = _run(
        [NYXO, "run"], os.path.join(TMP, "diff_nyxo", stem + ".nyx"), code
    )
    if cpy is None:
        print("%s: CPython side failed: %s" % (name, cpy_err))
        return 1
    if nyx is None:
        print("%s: NYXO side failed: %s" % (name, nyx_err))
        return 1
    a = _parse(cpy)
    b = _parse(nyx)
    diffs = 0
    for i, case in enumerate(cases):
        ea = a.get(i, "<missing output>")
        eb = b.get(i, "<missing output>")
        if ea != eb:
            diffs += 1
            print("DIFF %d: %s" % (i, case))
            print("  cpython: %s" % ea)
            print("  nyxo:    %s" % eb)
        elif verbose:
            print("ok   %d: %s -> %s" % (i, case, ea))
    print("%s: cases: %d differences: %d" % (name, len(cases), diffs))
    return diffs


def main(name, imports, cases, prelude=""):
    verbose = "-v" in sys.argv
    sys.exit(1 if run(name, imports, cases, prelude, verbose) else 0)
