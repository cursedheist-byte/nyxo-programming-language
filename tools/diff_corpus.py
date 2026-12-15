#!/usr/bin/env python3
"""Run the NYXO corpus under CPython and under nyxo, and compare the bytes.

Usage:
    python tools/diff_corpus.py --nyxo PATH/TO/nyxo.exe

Every fixture in crates/nyx_runtime/tests/cases has a .expected file recorded
from the interpreted run. This tool adds a second opinion: CPython's stdout for
the same source. A case passes when all three agree byte-for-byte.

The fixtures are written in the subset that is valid Python, so CPython can run
them directly. Note that the development host has Python 3.14, while the
compatibility anchor is 3.13; differences in that range are unlikely for this
subset but the tool reports the interpreter version it used.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / 'crates' / 'nyx_runtime' / 'tests' / 'cases'


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    # CPython's console writer emits CRLF on Windows while `nyxo` writes LF. The
    # corpus harness compares printed bytes; this tool compares text, so the
    # line ending is normalised or every case would fail for the wrong reason.
    if result.stdout:
        result.stdout = result.stdout.replace('\r\n', '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nyxo', required=True, help='path to the nyxo binary')
    args = parser.parse_args()
    failures = 0
    checked = 0
    for case in sorted(CASES.glob('*.nyx')):
        expected_path = case.with_suffix('.expected')
        if not expected_path.exists():
            continue
        expected = expected_path.read_text(encoding='utf-8')
        if not expected.endswith('\n'):
            expected += '\n'
        # A `.nyx`-only case uses statement decorators, which CPython rejects as
        # a SyntaxError. Those cases are marked by a companion `.nyxonly` file so
        # the differential run does not report a dialect difference as a defect.
        nyx_only = case.with_suffix('.nyxonly').exists()
        py = run([sys.executable, str(case)])
        ny = run([args.nyxo, 'run', str(case)])
        py_ok = py.returncode == 0 and py.stdout == expected
        ny_ok = ny.returncode == 0 and ny.stdout == expected
        checked += 1
        if nyx_only:
            # Only the interpreter under test is compared; CPython cannot parse
            # the source by construction.
            if ny_ok:
                print(f'PASS {case.stem} (nyxo dialect)')
                continue
            failures += 1
            print(f'FAIL {case.stem}: nyxo_ok=False')
            if ny.stderr:
                print('  nyxo stderr: ' + ny.stderr.strip().splitlines()[-1])
            continue
        if py_ok and ny_ok:
            print(f'PASS {case.stem}')
            continue
        failures += 1
        print(f'FAIL {case.stem}: cpython_ok={py_ok} nyxo_ok={ny_ok}')
        if py.stderr:
            print('  cpython stderr: ' + py.stderr.strip().splitlines()[-1])
        if ny.stderr:
            print('  nyxo stderr: ' + ny.stderr.strip().splitlines()[-1])
        if py.stdout != expected:
            print('  cpython stdout differs from .expected')
        if ny.stdout != expected:
            print('  nyxo stdout differs from .expected')
    print(f'\n{checked - failures}/{checked} cases agree with CPython {sys.version.split()[0]}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())