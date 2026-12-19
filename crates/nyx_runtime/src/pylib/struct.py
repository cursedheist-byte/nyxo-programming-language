
class Struct:
    """A compiled format string, with the module functions bound to it."""

    # A class body does not see the scope it was defined in, so the module is
    # imported to reach the functions rather than relying on a bare name.
    def __init__(self, format):
        import struct as _struct
        self.format = format
        self.size = _struct.calcsize(format)

    def pack(self, *values):
        import struct as _struct
        return _struct.pack(self.format, *values)

    def unpack(self, buffer):
        import struct as _struct
        return _struct.unpack(self.format, buffer)

    def unpack_from(self, buffer, offset=0):
        import struct as _struct
        return _struct.unpack_from(self.format, buffer, offset)

    def __repr__(self):
        return "Struct(%r)" % (self.format,)
