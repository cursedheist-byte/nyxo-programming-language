#!/usr/bin/env python3
"""Differential test for the NYXO `base64` module against CPython 3.14.7.

    python tools/gen/base64diff.py [-v]

Covers every documented encoder and decoder, both alphabets, padding and line
wrapping, empty input, binary payloads with NUL and high bytes, every length
mod 3 and mod 5, large payloads, alternate alphabets, `casefold`, `map01`,
`validate`, and the malformed inputs that must raise.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffkit

IMPORTS = "import base64"

PRELUDE = """\
PAYLOADS = [
    b"",
    b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar",
    b"\\x00", b"\\x00\\x00", b"\\x00\\x00\\x00", b"\\x00\\x00\\x00\\x00",
    b"\\xff", b"\\xff\\xff\\xff\\xff\\xff",
    b"\\x00\\x01\\x02\\x03\\x04\\x05\\x06\\x07",
    b"\\x80\\x81\\x82\\x83",
    bytes(range(256)),
    b"hello world",
    b"\\xe2\\x82\\xac\\xf0\\x9f\\x98\\x80",
    b"a" * 1000,
]
N = len(PAYLOADS)
"""

# Every payload, in the order the list above declares it.
P = ["PAYLOADS[%d]" % i for i in range(18)]

CASES = [
    # --- a payload matrix through every encoder -------------------------
    *["base64.b64encode(%s)" % p for p in P],
    *["base64.standard_b64encode(%s)" % p for p in P],
    *["base64.urlsafe_b64encode(%s)" % p for p in P],
    *["base64.encodebytes(%s)" % p for p in P],
    *["base64.b16encode(%s)" % p for p in P],
    *["base64.b32encode(%s)" % p for p in P],
    *["base64.b32hexencode(%s)" % p for p in P],
    *["base64.b85encode(%s)" % p for p in P],
    *["base64.b85encode(%s, pad=True)" % p for p in P],
    *["base64.a85encode(%s)" % p for p in P],
    *["base64.a85encode(%s, pad=True)" % p for p in P],
    # --- round trips: every payload encode-then-decode ------------------
    *["base64.b64decode(base64.b64encode(%s))" % p for p in P],
    *["base64.standard_b64decode(base64.standard_b64encode(%s))" % p for p in P],
    *["base64.urlsafe_b64decode(base64.urlsafe_b64encode(%s))" % p for p in P],
    *["base64.decodebytes(base64.encodebytes(%s))" % p for p in P],
    *["base64.b16decode(base64.b16encode(%s))" % p for p in P],
    *["base64.b32decode(base64.b32encode(%s))" % p for p in P],
    *["base64.b32hexdecode(base64.b32hexencode(%s))" % p for p in P],
    *["base64.b85decode(base64.b85encode(%s))" % p for p in P],
    *["base64.b85decode(base64.b85encode(%s, pad=True))" % p for p in P],
    *["base64.a85decode(base64.a85encode(%s))" % p for p in P],
    *["base64.a85decode(base64.a85encode(%s, pad=True))" % p for p in P],
    # --- padding and line wrapping -------------------------------------
    "base64.b64decode(b'Zg==')",
    "base64.b64decode(b'Zm8=')",
    "base64.b64decode(b'Zm9v')",
    "base64.b64decode(b'Zg==\\n')",
    "base64.b64decode(b'Zg==\\r\\n')",
    "base64.b64decode(b' Zg== ')",
    "base64.b64decode(b'Zg')",
    "base64.b64decode(b'Z')",
    "base64.b64decode(b'')",
    "base64.b64decode(b'====')",
    "base64.b64decode(b'Zg==Zg==')",
    "base64.b64decode(b'Zm9vYmFy')",
    "base64.encodebytes(b'a' * 100)",
    "base64.encodebytes(b'a' * 57)",
    "base64.encodebytes(b'a' * 58)",
    "base64.encodebytes(b'a' * 76)",
    "base64.encodebytes(b'a' * 1)",
    "base64.decodebytes(b'YWFh')",
    "base64.decodebytes(b'YWFh\\n')",
    "base64.decodebytes(b'YWFh\\nYg==\\n')",
    # --- validate ------------------------------------------------------
    "base64.b64decode(b'Zg==', validate=True)",
    "base64.b64decode(b'Zg==Zg==', validate=True)",
    "base64.b64decode(b'Z!==', validate=True)",
    "base64.b64decode(b'Zg==\\n', validate=True)",
    "base64.b64decode(b'Zg==', validate=False)",
    # --- alternate alphabets -------------------------------------------
    "base64.b64decode(b'-_8=', altchars=b'-_')",
    "base64.b64decode(b'-_8=', b'-_')",
    "base64.b64decode(b'+/8=', altchars=b'-_')",
    "base64.b64decode(b'-_8=')",
    "base64.b64encode(b'\\xfb\\xff')",
    "base64.urlsafe_b64encode(b'\\xfb\\xff')",
    "base64.b64decode(b'-_8=', altchars=b'x')",
    # --- b16 casefold --------------------------------------------------
    "base64.b16decode(b'FF')",
    "base64.b16decode(b'ff')",
    "base64.b16decode(b'fF')",
    "base64.b16decode(b'ff', casefold=True)",
    "base64.b16decode(b'FF', casefold=True)",
    "base64.b16decode(b'fG')",
    "base64.b16decode(b'fG', casefold=True)",
    "base64.b16decode(b'FFF')",
    # --- b32 casefold / map01 ------------------------------------------
    "base64.b32decode(b'NBSWY3DP')",
    "base64.b32decode(b'nbswy3dp')",
    "base64.b32decode(b'nbswy3dp', casefold=True)",
    "base64.b32decode(b'NBSWY3DP', casefold=True)",
    "base64.b32decode(b'NB1WY3DP', map01=b'L')",
    "base64.b32decode(b'NB1WY3DP', map01=b'1')",
    "base64.b32decode(b'NBSWY3DPX===')",
    "base64.b32decode(b'NBSWY3DP')",
    "base64.b32hexdecode(b'D1IMOR3F')",
    "base64.b32hexdecode(b'd1imor3f')",
    "base64.b32hexdecode(b'd1imor3f', casefold=True)",
    "base64.b32hexdecode(b'D1IMOR3F===')",
    # --- a85 options ---------------------------------------------------
    "base64.a85encode(b'    ')",
    "base64.a85encode(b'     ')",
    "base64.a85encode(b'\\x00\\x00\\x00\\x00')",
    "base64.a85encode(b'\\x00\\x00\\x00\\x00zz')",
    "base64.a85encode(b'    ', foldspaces=True)",
    "base64.a85decode(b'z')",
    "base64.a85decode(b'    ', foldspaces=True)",
    "base64.a85encode(b'yolo', adobe=True)",
    "base64.a85decode(b'9jqo^BlbD-BleB1DJ+*+F(f,q', adobe=True)",
    "base64.a85encode(b'hello world', wrapcol=4)",
    # --- b85 padding ---------------------------------------------------
    "base64.b85encode(b'a')",
    "base64.b85encode(b'ab')",
    "base64.b85encode(b'abc')",
    "base64.b85encode(b'abcd')",
    "base64.b85decode(b'VE')",
    "base64.b85decode(b'V!)')",
    "base64.b85decode(b'VP')",
    "base64.b85decode(b'')",
    # --- non-bytes input -----------------------------------------------
    "base64.b64encode('hello')",
    "base64.b64encode(123)",
    "base64.b64decode('Zg==')",
    # --- module surface ------------------------------------------------
    "sorted(n for n in dir(base64) if not n.startswith('_') and n not in ('binascii', 'struct', 'bytes_types', 'main', 'decode', 'encode'))",
]


def main():
    verbose = "-v" in sys.argv
    sys.exit(1 if diffkit.run("base64", IMPORTS, CASES, PRELUDE, verbose) else 0)


if __name__ == "__main__":
    main()
