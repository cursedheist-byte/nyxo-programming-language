
class StringIO:
    """A text file object backed by a string."""

    def __init__(self, initial_value="", newline="\n"):
        self._buffer = str(initial_value)
        self._pos = 0
        self.newline = newline
        self.closed = False

    def write(self, text):
        text = str(text)
        head = self._buffer[:self._pos]
        self._buffer = head + text + self._buffer[self._pos + len(text):]
        self._pos += len(text)
        return len(text)

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if size is None or size < 0:
            out = self._buffer[self._pos:]
            self._pos = len(self._buffer)
            return out
        out = self._buffer[self._pos:self._pos + size]
        self._pos += len(out)
        return out

    def readline(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        end = self._buffer.find("\n", self._pos)
        end = len(self._buffer) if end < 0 else end + 1
        if size is not None and size >= 0:
            end = min(end, self._pos + size)
        out = self._buffer[self._pos:end]
        self._pos = end
        return out

    def readlines(self, hint=-1):
        out = []
        while True:
            line = self.readline()
            if not line:
                return out
            out.append(line)

    def getvalue(self):
        return self._buffer

    def readable(self):
        return True

    def writable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=0):
        if whence == 1:
            pos = self._pos + pos
        elif whence == 2:
            pos = len(self._buffer) + pos
        self._pos = max(0, pos)
        return self._pos

    def tell(self):
        return self._pos

    def truncate(self, size=None):
        if size is None:
            size = self._pos
        self._buffer = self._buffer[:size]
        return size

    def close(self):
        self.closed = True

    def flush(self):
        return None

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return "<_io.StringIO object>"


class BytesIO:
    """A binary file object backed by a byte string."""

    def __init__(self, initial_value=b""):
        self._buffer = bytes(initial_value)
        self._pos = 0
        self.closed = False

    def write(self, data):
        data = bytes(data)
        head = self._buffer[:self._pos]
        self._buffer = head + data + self._buffer[self._pos + len(data):]
        self._pos += len(data)
        return len(data)

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if size is None or size < 0:
            out = self._buffer[self._pos:]
            self._pos = len(self._buffer)
            return out
        out = self._buffer[self._pos:self._pos + size]
        self._pos += len(out)
        return out

    def readline(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        end = self._buffer.find(b"\n", self._pos)
        end = len(self._buffer) if end < 0 else end + 1
        if size is not None and size >= 0:
            end = min(end, self._pos + size)
        out = self._buffer[self._pos:end]
        self._pos = end
        return out

    def getvalue(self):
        return self._buffer

    def readable(self):
        return True

    def writable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=0):
        if whence == 1:
            pos = self._pos + pos
        elif whence == 2:
            pos = len(self._buffer) + pos
        self._pos = max(0, pos)
        return self._pos

    def tell(self):
        return self._pos

    def close(self):
        self.closed = True

    def flush(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return "<_io.BytesIO object>"
