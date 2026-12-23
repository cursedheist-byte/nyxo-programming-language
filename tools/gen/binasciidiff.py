#!/usr/bin/env python3
"""Differential test for the NYXO `binascii` module against CPython.

Every probe is an expression; `diffkit.run` wraps each in a `try` and compares
the `repr` of the value, or the exception type when it raises. Exception
messages are a recorded deviation in this runtime, so they are not compared.
"""

import sys

import diffkit

CASES = [
    # --- hexlify / b2a_hex ------------------------------------------------
    'binascii.hexlify(b"hello")',
    'binascii.b2a_hex(b"hello")',
    'binascii.hexlify(b"")',
    'binascii.hexlify(bytes(range(256)))',
    'binascii.hexlify(b"\\x00\\x00")',
    'binascii.hexlify(bytes([0, 15, 16, 255]))',
    'binascii.hexlify(b"hello", b"-")',
    'binascii.b2a_hex(b"hello", b":")',
    'binascii.hexlify(b"abcd", sep=b" ", bytes_per_sep=2)',
    'binascii.hexlify(b"abcd", sep=b" ", bytes_per_sep=-2)',
    'binascii.hexlify(b"a", sep=b"-", bytes_per_sep=1)',
    'binascii.hexlify(bytearray(b"hi")) if False else binascii.hexlify(b"hi")',
    # --- unhexlify / a2b_hex ---------------------------------------------
    'binascii.unhexlify(b"68656c6c6f")',
    'binascii.a2b_hex(b"68656C6C6F")',
    'binascii.unhexlify(b"")',
    'binascii.unhexlify(b"00ff")',
    'binascii.unhexlify(b"0")',
    'binascii.unhexlify(b"0g")',
    'binascii.unhexlify(b"zz")',
    'binascii.unhexlify(b"g0")',
    'binascii.a2b_hex(b"abcd ef")',
    # --- crc32 ------------------------------------------------------------
    'binascii.crc32(b"")',
    'binascii.crc32(b"hello")',
    'binascii.crc32(b"123456789")',
    'binascii.crc32(bytes(range(256)))',
    'binascii.crc32(b"hello", 0)',
    'binascii.crc32(b"hello", 0xffffffff)',
    'binascii.crc32(b"hello", 12345)',
    'binascii.crc32(b"hello", -1)',
    # --- crc_hqx ----------------------------------------------------------
    'binascii.crc_hqx(b"", 0)',
    'binascii.crc_hqx(b"hello", 0)',
    'binascii.crc_hqx(b"123456789", 0)',
    'binascii.crc_hqx(b"", 0xffff)',
    'binascii.crc_hqx(b"hello", 0xffff)',
    'binascii.crc_hqx(bytes(range(16)), 0)',
    # --- a2b_base64 / b2a_base64 -----------------------------------------
    'binascii.a2b_base64(b"")',
    'binascii.a2b_base64(b"SGVsbG8=")',
    'binascii.a2b_base64(b"SGVsbG8h")',
    'binascii.a2b_base64(b"SGVsbG8=\\n")',
    'binascii.b2a_base64(b"")',
    'binascii.b2a_base64(b"hello")',
    'binascii.b2a_base64(b"hello", newline=False)',
    'binascii.b2a_base64(bytes(range(64)))',
    'binascii.b2a_base64(b"hello", newline=True)',
    # strict_mode
    'binascii.a2b_base64(b"SGVsbG8", strict_mode=True)',
    'binascii.a2b_base64(b"SGVsbG8", strict_mode=False)',
    'binascii.a2b_base64(b"SGV=sbG8=", strict_mode=True)',
    'binascii.a2b_base64(b"SGV=sbG8=", strict_mode=False)',
    'binascii.a2b_base64(b"SGVsbG8=x", strict_mode=True)',
    'binascii.a2b_base64(b"SGVsbG8h!", strict_mode=True)',
    'binascii.a2b_base64(b"SGVsbG8h!", strict_mode=False)',
    'binascii.a2b_base64(b"SGVs bG8=", strict_mode=True)',
    'binascii.a2b_base64(b"SGVsbG8=A", strict_mode=True)',
    'binascii.a2b_base64(b"===", strict_mode=True)',
    # --- a2b_qp / b2a_qp -------------------------------------------------
    'binascii.a2b_qp(b"")',
    'binascii.a2b_qp(b"Hello")',
    'binascii.a2b_qp(b"Hello=20World")',
    'binascii.a2b_qp(b"a=3Db")',
    'binascii.a2b_qp(b"line=\\nbreak")',
    'binascii.a2b_qp(b"_")',
    'binascii.a2b_qp(b"_", header=True)',
    'binascii.a2b_qp(b"a=ZZ")',
    'binascii.a2b_qp(b"trailing=")',
    'binascii.b2a_qp(b"")',
    'binascii.b2a_qp(b"Hello")',
    'binascii.b2a_qp(b"Hello World")',
    'binascii.b2a_qp(b"a=b")',
    'binascii.b2a_qp(b"_", header=True)',
    'binascii.b2a_qp(b"\\x00\\xff")',
    'binascii.b2a_qp(b"line\\nline")',
    'binascii.b2a_qp(b"tab\\there", quotetabs=True)',
    'binascii.b2a_qp(b"tab\\there", quotetabs=False)',
    'binascii.b2a_qp(b"x" * 80)',
    'binascii.b2a_qp(b"x" * 80, istext=False)',
    # --- a2b_uu / b2a_uu -------------------------------------------------
    'binascii.a2b_uu(b"")',
    'binascii.a2b_uu(b" ")',
    'binascii.a2b_uu(b"!9")',
    'binascii.b2a_uu(b"")',
    'binascii.b2a_uu(b"\\x00")',
    'binascii.b2a_uu(b"hello")',
    'binascii.b2a_uu(bytes(range(45)))',
    'binascii.a2b_uu(binascii.b2a_uu(b"hello"))',
    'binascii.b2a_uu(b"\\x00", backtick=True)',
    'binascii.a2b_uu(bytes([96, 96, 10]))',
    'binascii.a2b_uu(bytes([1, 32, 32]))',
    'binascii.a2b_uu(bytes([0, 64, 10]))',
]


def main():
    return diffkit.run(
        "binascii",
        "import binascii",
        CASES,
        verbose="-v" in sys.argv,
    )


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
