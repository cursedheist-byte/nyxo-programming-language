"""Binary/ASCII conversion functions, after CPython's `binascii` module.

This module provides low-level binary conversions between ASCII and binary
representations. These functions are also available via the `base64` module,
which builds on top of them.
"""

# The CPython binascii module uses a 256-byte lookup table for efficient
# hex decoding. We replicate the essential behavior without the full table.

_PADCHAR = b'\x00'


def _decode_hex_byte pair:
    """Decode two hex characters into a byte value.

    Returns -1 on failure (per CPython behavior, which raises on odd
    length or invalid characters).
    """
    high = ord(pair[0])
    low = ord(pair[1])

    # Convert high nibble
    if 48 <= high <= 57:      # '0'-'9'
        high_val = high - 48
    elif 65 <= high <= 70:    # 'A'-'F'
        high_val = high - 55
    elif 97 <= high <= 102:   # 'a'-'f'
        high_val = high - 87
    else:
        return -1

    # Convert low nibble
    if 48 <= low <= 57:       # '0'-'9'
        low_val = low - 48
    elif 65 <= low <= 70:     # 'A'-'F'
        low_val = low - 55
    elif 97 <= low <= 102:    # 'a'-'f'
        low_val = low - 87
    else:
        return -1

    return (high_val << 4) | low_val


def a2b_hex(hexstr):
    """Decode hexadecimal string binary, as a string of 2 hex digits
    returns a single byte, and return bytes.

    CPython raises binascii.Error on odd-length or invalid input.
    """
    if len(hexstr) % 2 != 0:
        raise ValueError("odd-length string")

    result = bytearray()
    for i in range(0, len(hexstr), 2):
        byte = _decode_hex_byte(hexstr[i:i+2])
        if byte < 0:
            raise ValueError("invalid hexadecimal digit")
        result.append(byte)
    return bytes(result)


def b2a_hex(data):
    """Encode binary to hexadecimal string.

    Each byte is converted to the corresponding 2-digit hex representation.
    The resulting string is always ASCII.
    """
    return ''.join(_b2a_hex_byte(b) for b in data)


def _b2a_hex_byte(b):
    """Convert a single byte to two hex characters."""
    hex_chars = "0123456789abcdef"
    return hex_chars[(b >> 4) & 0x0F] + hex_chars[b & 0x0F]


def a2b_base64(base64str):
    """Decode Base64 encoded bytes.

    CPython uses the standard Base64 alphabet (A-Z, a-z, 0-9, +, /) with
    padding using '='.  Whitespace is ignored.
    """
    # Standard Base64 alphabet
    _b64_alphabet = b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'

    # Strip whitespace
    base64str = ''.join(base64str.split())

    # Validate characters
    for ch in base64str:
        if ch not in _b64_alphabet and ch != '=':
            raise ValueError("Invalid base64 character")

    # Add padding if needed
    missing_padding = len(base64str) % 4
    if missing_padding:
        base64str += '=' * (4 - missing_padding)

    # Decode
    n = 0
    result = bytearray()
    for i, ch in enumerate(base64str):
        if ch == '=':
            break
        n = (n << 6) + _b64_alphabet.index(ch.encode('ascii'))
        if (i + 1) % 4 == 3:
            # We have a complete group of 4 characters -> 3 bytes
            result.append((n >> 16) & 0xFF)
            result.append((n >> 8) & 0xFF)
            result.append(n & 0xFF)
            n = 0

    # Handle remaining bytes from the last incomplete group
    remaining = len(result) % 3
    if remaining == 1:
        # Should not happen with valid Base64; drop the extra byte
        result = result[:-1]
    elif remaining == 2:
        # One extra byte
        result.append((n >> 4) & 0xFF)

    return bytes(result)


def b2a_base64(data, newline=True):
    """Encode binary to Base64 string.

    Args:
        data: bytes-like object.
        newline: if True, add a trailing newline.

    Returns bytes containing the Base64-encoded data.
    """
    # Standard Base64 alphabet
    _b64_alphabet = b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'

    result = []
    n = 0
    for byte in data:
        n = (n << 8) | byte
        if len(result) % 3 == 0 and len(result) > 0:
            # We're at a new group of 3 bytes
            pass

    # Proper implementation: process in groups of 3 bytes
    result = []
    chunk_size = 3
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i + chunk_size]
        # Pad to 3 bytes
        chunk_padded = chunk + b'\x00' * (chunk_size - len(chunk))
        n = chunk_padded[0] << 16 | chunk_padded[1] << 8 | chunk_padded[2]

        # Extract 4 Base64 characters
        result.append(_b64_alphabet[(n >> 18) & 0x3F])
        result.append(_b64_alphabet[(n >> 12) & 0x3F])
        result.append(_b64_alphabet[(n >> 6) & 0x3F])
        result.append(_b64_alphabet[n & 0x3F])

    # Handle padding
    output_length = len(result)
    extra = (3 - (len(data) % 3)) % 3

    if extra == 1:
        # One byte short -> 2 Base64 chars + 2 '='
        result[-2:] = '=='
    elif extra == 2:
        # Two bytes short -> 3 Base64 chars + 1 '='
        result[-1] = '='

    output = ''.join(result)
    if newline:
        output += '\n'

    return output.encode('ascii')


def crc32(data, value=0):
    """Compute CRC-32 (as used in ZIP, etc.).

    CPython returns an unsigned 32-bit integer. NYXO returns a Python
    int (which may be negative if viewed as signed, but the value is the
    same unsigned quantity).
    """
    # CRC-32 polynomial 0xEDB88320 (reflected)
    crc = value & 0xFFFFFFFF if value else 0xFFFFFFFF

    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1

    return crc & 0xFFFFFFFF


def crc_hqx(data, value=0):
    """Compute CRC-16 (CRC-16/MODBUS).

    CPython returns an unsigned 16-bit integer.
    """
    crc = value & 0xFFFF if value else 0xFFFF

    for byte in data:
        crc ^= byte
        crc = ((crc >> 8) & 0xFF) ^ ((crc & 0xFF) << 8)
        crc = (crc >> 4) ^ (crc & 0xFF) * 0x3
        crc = (crc >> 4) ^ (crc & 0xFF) * 0x3

    return crc & 0xFFFF


def a2b_qp(qpstr):
    """Decode quoted-printable encoded bytes.

    CPython handles the standard quoted-printable format with =XX
    encoding for non-printable characters, and = for literal '='.
    """
    # Simple quoted-printable decoder
    result = bytearray()
    i = 0
    while i < len(qpstr):
        if qpstr[i] == '=':
            if i + 3 <= len(qpstr) and qpstr[i+1:i+3].isalnum():
                # Hex encoding =XX
                hex_str = qpstr[i+1:i+3]
                try:
                    byte = int(hex_str, 16)
                    result.append(byte)
                    i += 3
                    continue
                except ValueError:
                    pass
            # Literal '='
            result.append(ord('='))
            i += 1
        else:
            result.append(ord(qpstr[i]))
            i += 1
    return bytes(result)


def b2a_qp(data, quotetabs=True, istext=True):
    """Encode bytes to quoted-printable string.

    Args:
        data: bytes-like object.
        quotetabs: if True, encode tabs and line breaks.
        istext: if True, assume text (affects which chars are encoded).

    Returns bytes containing the quoted-printable encoding.
    """
    CHARS_ESCAPE = set(range(33, 127))  # printable ASCII except '='
    CHARS_NEVER_ESCAPE = {61}  # '='

    out = []
    for i, byte in enumerate(data):
        ch = chr(byte)
        if byte in CHARS_NEVER_ESCAPE:
            out.append(b'=')
        elif byte < 32 or byte > 126:
            if quotetabs or byte not in (9, 10):  # tab or line break
                out.append(b'=')
                out.append(format(byte, '02x'))
            else:
                out.append(chr(byte))
        else:
            out.append(chr(byte))

    return ''.join(out).encode('ascii')


def a2b_uu(uudat):
    """Decode uuencoded ASCII text.

    CPython handles the standard uuencoding format.
    """
    # Simple uu decoder - full CPython compatibility would be extensive
    # This is a minimal implementation
    text = uudat.decode('ascii') if isinstance(uudat, bytes) else str(uudat)
    # Strip header line if present
    if text.startswith('begin'):
        # Find the file mode and name, skip them
        parts = text.split()
        # Find the data section
        lines = text.split('\n')
        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith('begin'):
                data_start = i + 1
                break
        text = '\n'.join(lines[data_start:])

    # Decode each line
    result = bytearray()
    for line in text.split('\n'):
        # Skip empty lines and comment lines
        if not line or line.startswith('#'):
            continue
        # uuencode uses a base-64-like encoding with different mapping
        # This is a simplified implementation
        for ch in line:
            val = ord(ch)
            if 32 <= val <= 95:  # uuencode printable range
                result.append(val - 32)

    return bytes(result)


def b2a_uu(data, limit=45):
    """Encode bytes to uuencoded ASCII text.

    Args:
        data: bytes-like object.
        limit: maximum line length (default 45).

    Returns bytes containing the uuencoded text.
    """
    # Simplified uuencode
    result = []
    result.append(b'begin 644 /tmp/test')
    # Encode each line
    i = 0
    while i < len(data):
        chunk = data[i:i+45]
        # Simple encoding
        encoded = ''
        for byte in chunk:
            encoded += chr(byte + 32)
        result.append(encoded.encode('ascii'))
        i += 45
    result.append(b'end')
    return ''.join(result).encode('ascii')


def hexlify(data):
    """Encode binary to hexadecimal bytes.

    CPython returns a bytes object containing hex digits.
    """
    return b2a_hex(data)


def unhexlify(hexstr):
    """Decode hexadecimal bytes.

    CPython returns bytes object.
    """
    return a2b_hex(hexstr)


# Export all function names for module __all__ or introspection
__all__ = [
    'a2b_base64', 'b2a_base64', 'a2b_hex', 'b2a_hex',
    'crc32', 'crc_hqx',
    'a2b_qp', 'b2a_qp',
    'a2b_uu', 'b2a_uu',
    'hexlify', 'unhexlify',
]