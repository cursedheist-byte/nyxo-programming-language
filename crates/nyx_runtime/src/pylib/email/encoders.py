"""Encodings and related functions for message payloads."""

__all__ = [
    "encode_7or8bit",
    "encode_base64",
    "encode_noop",
    "encode_quopri",
]

from base64 import encodebytes as _bencode

import email.quoprimime


def _qencode(s):
    enc = email.quoprimime.body_encode(s)
    # A space is legal in a body but not in an encoded word, so it is escaped
    # here rather than in the shared encoder.
    return enc.replace(" ", "=20")


def encode_base64(msg):
    """Encode the message's payload in base64.

    The appropriate `Content-Transfer-Encoding` header is added.
    """
    orig = msg.get_payload(decode=True)
    encdata = str(_bencode(orig), "ascii")
    msg.set_payload(encdata)
    msg["Content-Transfer-Encoding"] = "base64"


def encode_quopri(msg):
    """Encode the message's payload in quoted-printable.

    The appropriate `Content-Transfer-Encoding` header is added.
    """
    orig = msg.get_payload(decode=True)
    encdata = _qencode(orig.decode("latin-1"))
    msg.set_payload(encdata)
    msg["Content-Transfer-Encoding"] = "quoted-printable"


def encode_7or8bit(msg):
    """Set the `Content-Transfer-Encoding` header to 7bit or 8bit."""
    orig = msg.get_payload(decode=True)
    if orig is None:
        # A message with no payload has always been reported as 7bit.
        msg["Content-Transfer-Encoding"] = "7bit"
        return
    # Decoding as ASCII is the test: it succeeds exactly when every octet is
    # 7-bit, which is what the header is describing.
    try:
        orig.decode("ascii")
    except UnicodeError:
        msg["Content-Transfer-Encoding"] = "8bit"
    else:
        msg["Content-Transfer-Encoding"] = "7bit"


def encode_noop(msg):
    """Do nothing."""
