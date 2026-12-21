#!/usr/bin/env python3
"""Differential test for the NYXO `binascii` module against CPython.

Runs one batch of expressions through CPython and one through NYXO and
compares the two outputs line by line.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = os.environ.get("NYXO", "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe")
TMP = os.environ.get("NYXO_TMP", "E:/nyxo-scratch")

CASES = [
    # a2b_hex / b2a_hex
    'binascii.a2b_hex("48656c6c6f")',
    'binascii.b2a_hex(b"Hello")',
    'binascii.a2b_hex("4a71756c6174696f6e")',
    'binascii.b2a_hex(b"question")',
    # hexlify / unhexlify
    'binascii.hexlify(b"hello")',
    'binascii.unhexlify("68656c6c6f")',
    'binascii.hexlify(b""),',
    'binascii.unhexlify("")',
    # crc32
    'binascii.crc32(b"hello")',
    'binascii.crc32(b"")',
    'binascii.crc32(b"abcdefghijklmnopqrstuvwxyz0123456789")',
    # crc_hqx
    'binascii.crc_hqx(b"hello")',
    'binascii.crc_hqx(b"")',
    # a2b_base64 / b2a_base64
    'binascii.a2b_base64("SGVsbG8=")',
    'binascii.b2a_base64(b"hello")',
    'binascii.a2b_base64("")',
    'binascii.b2a_base64(b"")',
    # a2b_qp / b2a_qp
    'binascii.a2b_qp("Hello")',
    'binascii.b2a_qp(b"Hello")',
    # a2b_uu / b2a_uu
    'binascii.a2b_uu("begin 644 /tmp/test\\nHello!\\nend")',
    'binascii.b2a_uu(b"Hello")',
]

def run_cpython(code):
    path = os.path.join(TMP, "bin_cpy.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write("import binascii\n")
        f.write(code)
    out = subprocess.run([sys.executable, path], capture_output=True, text=True)
    return out.stdout


def run_nyxo(code):
    path = os.path.join(TMP, "bin_nyx.nyx")
    with open(path, "w", encoding="utf-8") as f:
        f.write("import binascii\n")
        f.write(code)
    out = subprocess.run([NYXO, "run", path], capture_output=True, text=True)
    return out.stdout


def main():
    body = []
    for i, case in enumerate(CASES):
        body.append("print(%d, repr(%s))\n" % (i, case))
    code = "".join(body)
    a = run_cpython(code).replace("\r\n", "\n").splitlines()
    b = run_nyxo(code).replace("\r\n", "\n").splitlines()
    diffs = 0
    for i, case in enumerate(CASES):
        ea = a[i] if i < len(a) else "<missing>"
        eb = b[i] if i < len(b) else "<missing>"
        if ea != eb:
            diffs += 1
            print("DIFF case %d: %s" % (i, case))
            print("  cpython: %s" % ea)
            print("  nyxo:    %s" % eb)
    print("cases: %d differences: %d" % (len(CASES), diffs))
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
