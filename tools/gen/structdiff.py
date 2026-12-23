#!/usr/bin/env python3
"""Differential test for the NYXO `struct` module against CPython 3.14.7.

    python tools/gen/structdiff.py [-v]

Covers the format codes and operations the NYXO native implementation
exposes: calcsize, pack, unpack, unpack_from, Struct, and the common
standard-size byte orders. pack_into is intentionally omitted because the
current NYXO implementation raises NotImplementedError (no writable
buffer). Exception type is compared, not message text (see diffkit).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffkit

IMPORTS = "import struct"

# Values chosen to exercise sign, zero, and end-of-range boundaries for
# the widths the native implementation supports.
CASES = [
    # --- calcsize ------------------------------------------------------
    "struct.calcsize('x')",
    "struct.calcsize('c')",
    "struct.calcsize('b')",
    "struct.calcsize('B')",
    "struct.calcsize('?')",
    "struct.calcsize('h')",
    "struct.calcsize('H')",
    "struct.calcsize('i')",
    "struct.calcsize('I')",
    "struct.calcsize('l')",
    "struct.calcsize('L')",
    "struct.calcsize('q')",
    "struct.calcsize('Q')",
    "struct.calcsize('f')",
    "struct.calcsize('d')",
    "struct.calcsize('e')",
    "struct.calcsize('4s')",
    "struct.calcsize('10p')",
    "struct.calcsize('>hhl')",
    "struct.calcsize('<ii')",
    "struct.calcsize('!H')",
    "struct.calcsize('3b')",
    "struct.calcsize('0s')",
    "struct.calcsize('')",

    # --- pack/unpack round trips (standard byte orders) ----------------
    "struct.unpack('>b', struct.pack('>b', 127))",
    "struct.unpack('>b', struct.pack('>b', -128))",
    "struct.unpack('>B', struct.pack('>B', 255))",
    "struct.unpack('<h', struct.pack('<h', -32768))",
    "struct.unpack('<h', struct.pack('<h', 32767))",
    "struct.unpack('>H', struct.pack('>H', 65535))",
    "struct.unpack('<i', struct.pack('<i', -1))",
    "struct.unpack('<I', struct.pack('<I', 0xffffffff))",
    "struct.unpack('>l', struct.pack('>l', 0x7fffffff))",
    "struct.unpack('>L', struct.pack('>L', 0xffffffff))",
    "struct.unpack('<q', struct.pack('<q', -1))",
    "struct.unpack('<q', struct.pack('<q', 2**62))",
    "struct.unpack('>Q', struct.pack('>Q', 2**63))",
    "struct.unpack('<?', struct.pack('<?', True))",
    "struct.unpack('<?', struct.pack('<?', False))",
    "struct.unpack('>f', struct.pack('>f', 1.5))",
    "struct.unpack('<d', struct.pack('<d', 1.5))",
    "struct.unpack('>e', struct.pack('>e', 1.5))",
    "struct.unpack('>4s', struct.pack('>4s', b'abcd'))",
    "struct.unpack('>4s', struct.pack('>4s', b'ab'))",
    "struct.unpack('>4s', struct.pack('>4s', b'abcdef'))",
    "struct.unpack('>10p', struct.pack('>10p', b'hello'))",
    "struct.unpack('>10p', struct.pack('>10p', b'hello world!!!'))",
    "struct.unpack('>c', struct.pack('>c', b'Z'))",
    "struct.unpack('>x', struct.pack('>x'))",

    # --- multi-value ---------------------------------------------------
    "struct.unpack('>bBhHiIqQ', struct.pack('>bBhHiIqQ', -1, 2, -3, 4, -5, 6, -7, 8))",
    "struct.unpack('<3b', struct.pack('<3b', 1, 2, 3))",
    "struct.unpack('>2h', struct.pack('>2h', 1000, -1000))",

    # --- unpack_from / offset -----------------------------------------
    "struct.unpack_from('>H', bytes([0,1,2,3]), 1)",
    "struct.unpack_from('>H', bytes([0,1,2,3]), 2)",

    # --- Struct object -------------------------------------------------
    "struct.Struct('>h').size",
    "struct.Struct('>h').format",
    "struct.Struct('>h').pack(42)",
    "struct.Struct('>h').unpack(bytes([0, 42]))",
    "struct.Struct('<2i').unpack(struct.Struct('<2i').pack(10, 20))",

    # --- whitespace in formats ----------------------------------------
    "struct.calcsize('> I')",
    "struct.calcsize('> 2h')",
    "struct.unpack('> h', struct.pack('> h', 42))",

    # --- range / type errors (type compared, not message) ------------
    "struct.pack('>B', 256)",
    "struct.pack('>B', -1)",
    "struct.pack('>b', 128)",
    "struct.pack('>b', -129)",
    "struct.pack('>H', 65536)",
    "struct.pack('>h', 32768)",
    "struct.pack('>I', 4294967296)",
    "struct.pack('>i', 2147483648)",
    "struct.pack('>Q', -1)",
    "struct.pack('>q', 1.5)",
    "struct.calcsize('x3')",

    # --- native alignment (`@` is the default) ------------------------
    # Byte-sized codes never align, and a wider field is padded up to its
    # own alignment rather than the whole struct being rounded.
    "struct.calcsize('@b')",
    "struct.calcsize('@bh')",
    "struct.calcsize('@bi')",
    "struct.calcsize('@bq')",
    "struct.calcsize('@qb')",
    "struct.calcsize('@qh')",
    "struct.calcsize('@qd')",
    "struct.calcsize('@qqb')",
    "struct.calcsize('@bhd')",
    "struct.calcsize('@cl')",
    "struct.calcsize('@?b')",
    "struct.calcsize('@3bi')",
    "struct.calcsize('@b3i')",
    "struct.calcsize('@sb')",
    "struct.calcsize('@sd')",
    "struct.calcsize('@pd')",
    "struct.calcsize('@ll')",
    "struct.calcsize('@3h')",
    "struct.calcsize('@qbq')",
    "struct.calcsize('@xq')",
    "struct.calcsize('@qx')",
    "struct.calcsize('@x3q')",
    "struct.calcsize('@0q')",
    "struct.calcsize('@b0q')",
    "struct.calcsize('@0b')",
    # Standard mode (`=` and the prefixes) has no alignment at all.
    "struct.calcsize('=bh')",
    "struct.calcsize('=bq')",
    "struct.calcsize('=qb')",
    "struct.calcsize('<bhd')",
    "struct.calcsize('<qb')",
    "struct.calcsize('>bq')",
    "struct.calcsize('=xq')",
    # Packing must leave the padding between fields, not after them.
    "struct.pack('@bq', 1, 2)",
    "struct.pack('@qb', 1, 2)",
    "struct.pack('@bh', 1, 2)",
    "struct.pack('@bhd', 1, 2, 3.0)",
    "struct.pack('@3bi', 1, 2, 3, 4)",
    "struct.unpack('@bq', bytes([1]) + bytes(7) + bytes([2]) + bytes(7))",
    "struct.unpack('@bhd', bytes([1, 0, 2, 0]) + bytes(4) + bytes([0, 0, 0, 0, 0, 0, 8, 64]))",
    "struct.Struct('@bq').size",
    "struct.Struct('@bq').pack(1, 2)",

    # --- native-only codes --------------------------------------------
    # `n`, `N` and `P` are pointer-sized, so they have no standard size and
    # are bad chars under `=`, `<` and `>`.
    "struct.calcsize('n')",
    "struct.calcsize('N')",
    "struct.calcsize('P')",
    "struct.calcsize('@n')",
    "struct.calcsize('@N')",
    "struct.calcsize('@P')",
    "struct.calcsize('=n')",
    "struct.calcsize('<n')",
    "struct.calcsize('>n')",
    "struct.calcsize('=N')",
    "struct.calcsize('<N')",
    "struct.calcsize('>N')",
    "struct.calcsize('=P')",
    "struct.calcsize('<P')",
    "struct.calcsize('>P')",
    # `n` is a signed size_t, so it sign-extends from eight bytes.
    "struct.unpack('@n', struct.pack('@n', -1))",
    "struct.unpack('@n', struct.pack('@n', -2**40))",
    "struct.unpack('@n', struct.pack('@n', 2**40))",
    "struct.unpack('n', struct.pack('n', -5))",
    "struct.unpack('@q', struct.pack('@q', -1))",
    "struct.calcsize('nq')",
    "struct.calcsize('@nq')",

    # --- byte-order character placement -------------------------------
    # Only the first character may select the mode; a second one anywhere is
    # a bad char, and whitespace may not precede the format.
    "struct.calcsize('<@b')",
    "struct.calcsize('=@b')",
    "struct.calcsize('=@')",
    "struct.calcsize(' @b')",
    "struct.calcsize('@ b')",
    "struct.calcsize('=2 b')",
    "struct.calcsize('2 b')",
    "struct.calcsize('b 2c')",
    "struct.calcsize('@+i')",
    "struct.calcsize('@t')",
    "struct.calcsize('10p')",
    "struct.calcsize('@i0s')",

    # --- error cases (type compared, not message) ---------------------
    "struct.pack('>h', 1, 2)",
    "struct.pack('>h')",
    "struct.unpack('>h', b'x')",
    "struct.calcsize('Z')",
    "struct.pack('>c', b'abc')",
]

if __name__ == "__main__":
    diffkit.main("struct", IMPORTS, CASES)
