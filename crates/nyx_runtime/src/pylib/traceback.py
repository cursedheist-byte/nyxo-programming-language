"""`traceback`, for printing and formatting exceptions.

There are no traceback objects in this tier yet: an exception carries a type, a
message and a chain, but not the frames it passed through. So the functions here
render the exception and its `__cause__`/`__context__` chain, which is the part
that carries the meaning, and leave the frame list out. § deviation 27 records
that.

Every formatter takes an `exc` argument the way CPython's do, falls back to
`sys.exc_info()[1]`, and writes to `file` only where the function is documented
to print.
"""

import sys

# A newline written as a name, so the format strings read as text rather than
# as escape sequences the module source has to protect.
NL = chr(10)


def _exception_of(exc):
    """The exception to render: the argument, or the one being handled."""
    if exc is not None:
        return exc
    return sys.exc_info()[1]


def _class_name(exc):
    return type(exc).__name__


def _message(exc):
    # `str(exc)` is the right answer, not `str(exc.args[0])`: `KeyError` prints
    # its key with `repr` while every other exception uses `str`, and that rule
    # lives in the exception object.
    return str(exc)


def _format_exception_only(exc):
    """The `ValueError: message` line, without a trailing newline."""
    message = _message(exc)
    if message == "":
        return _class_name(exc)
    return _class_name(exc) + ": " + message


def _format_frames(exc):
    """The `File ..., line ..., in ...` lines an exception passed through.

    An exception carries `__frames__` only once a handler caught it, because the
    frames are collected while it unwinds. Outside a handler there is nothing to
    print.
    """
    frames = getattr(exc, "__frames__", None)
    if frames is None:
        return ""
    out = []
    for f in frames:
        out.append('  File "' + f[0] + '", line ' + str(f[1]) + ", in " + f[2] + NL)
        # The source line and a caret under the failing column, which is what
        # CPython has printed since 3.11. A frame with no recorded text prints
        # neither, so a frame from a compiled or anonymous source stays short.
        text = f[4] if len(f) > 4 else ""
        is_call = f[5] if len(f) > 5 else False
        if text != "":
            out.append("    " + text.strip() + NL)
            # CPython underlines the failing expression in a call frame. A
            # `raise` statement is anchored as a whole, so it prints no caret.
            if is_call:
                indent = len(text) - len(text.lstrip())
                column = f[3] - 1
                if column < indent:
                    column = indent
                out.append("    " + " " * column + "^" + NL)
    return "".join(out)


def _chain_of(exc):
    """The causes leading to `exc`, outermost first."""
    out = []
    seen = []
    current = exc
    while current is not None:
        for prior in seen:
            if prior is current:
                return out
        seen.append(current)
        out.insert(0, current)
        nxt = getattr(current, "__cause__", None)
        if nxt is None:
            context = getattr(current, "__context__", None)
            suppressed = getattr(current, "__suppress_context__", False)
            if context is not None and not suppressed:
                nxt = context
        current = nxt
    return out


def format_exception_only(exc, /, value=None):
    """`ValueError: message`, as a list of lines.

    The three-argument form takes the type and the value separately, so the line
    is built from them rather than from an exception object: `value` supplies
    the message and `exc` supplies the name.

    An explicit `None` is not "the exception being handled": CPython renders it
    as `NoneType: None`, which is what passing `None` where an exception is
    expected produces everywhere else too.
    """
    if value is not None:
        name = _type_name(exc)
        message = str(value)
        return [name + (": " + message if message != "" else "") + NL]
    if exc is None:
        return ["NoneType: None" + NL]
    return [_format_exception_only(exc) + NL]


def _type_name(obj):
    """The name of a class or of an exception instance."""
    if isinstance(obj, type):
        return obj.__name__
    return type(obj).__name__


def format_exception(exc, /, value=None, tb=None, limit=None, chain=True):
    """The whole report, as a list of lines.

    The three-argument form names the type and the value separately, so the
    value is what the report renders; `exc` alone is an exception instance.
    """
    target = value if value is not None else _exception_of(exc)
    if target is None:
        return []
    out = []
    chain_items = [target]
    if chain:
        chain_items = _chain_of(target)
    for item in chain_items:
        frames = _format_frames(item)
        if frames != "" or item is target:
            out.append("Traceback (most recent call last):" + NL)
            out.append(frames)
        if item is not target:
            out.append(_format_exception_only(item) + "\n\n")
            out.append("The above exception was the direct cause of the following exception:\n\n")
    out.append(_format_exception_only(target) + "\n")
    return out


def format_exc(limit=None, chain=True):
    """`format_exception` for the exception currently being handled."""
    return format_exception(None, None, None, limit, chain)


def print_exception(exc, /, value=None, tb=None, limit=None, file=None, chain=True):
    """Writes `format_exception` to `file`, defaulting to stderr."""
    text = "".join(format_exception(exc, value, tb, limit, chain))
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def print_exc(limit=None, file=None, chain=True):
    """`print_exception` for the exception currently being handled."""
    print_exception(None, None, None, limit, file, chain)


def print_tb(tb, limit=None, file=None):
    """Writes a stored traceback, of which this tier has none."""
    if tb is None:
        return


def format_tb(tb, limit=None):
    """`format_exception` without the exception line."""
    return []


def extract_tb(tb, limit=None):
    """The frames of a stored traceback, as `FrameSummary` values."""
    return []


def format_stack(f=None, limit=None):
    """The current call stack, which this tier does not expose."""
    return []


def print_stack(f=None, limit=None, file=None):
    """Writes `format_stack`, which is empty here."""
    text = "".join(format_stack(f, limit))
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def extract_stack(f=None, limit=None):
    """The current frames, as `FrameSummary` values."""
    return []


def format_exception_only_lines(exc):
    """The exception line split into its own list, matching `format_exception_only`."""
    return format_exception_only(exc)


class TracebackException:
    """A captured exception, formatted without holding the live frames.

    This is the value `format_exception` builds internally, exposed so a
    program can keep a report after the exception has been handled.
    """

    def __init__(self, exc_type, exc_value, exc_traceback=None, **kwargs):
        self.exc_type = exc_type
        self.exc_value = exc_value
        self.exc_traceback = exc_traceback
        self.__cause__ = None
        self.__context__ = None
        self.__suppress_context__ = False
        self.stack = StackSummary()

    @property
    def exc_type_str(self):
        """The type's name, which is what a formatted report prints."""
        return self.exc_type.__name__

    @classmethod
    def from_exception(cls, exc, **kwargs):
        return cls(type(exc), exc, getattr(exc, "__traceback__", None), **kwargs)

    # A method that shares a name with a module function resolves the bare name
    # to itself, so the module object is used to reach the function.
    def format(self, chain=True):
        import traceback as _tb
        if self.exc_value is not None:
            return _tb.format_exception(self.exc_value, chain=chain)
        return _tb.format_exception(self.exc_type, chain=chain)

    def format_exception_only(self):
        """A generator, as the module function is."""
        import traceback as _tb
        for line in _tb.format_exception_only(self.exc_type, self.exc_value):
            yield line

    def __str__(self):
        # CPython prints the captured value, not the whole report.
        return str(self.exc_value)

    def __repr__(self):
        return "<TracebackException %r>" % (self.exc_type_str,)


class FrameSummary:
    """One frame of a stack, as `extract_tb` reports it."""

    def __init__(self, filename, lineno, name, line=None):
        self.filename = filename
        self.lineno = lineno
        self.name = name
        self.line = line

    def __repr__(self):
        return "FrameSummary(" + repr(self.filename) + ", " + str(self.lineno) + ", " + repr(self.name) + ")"


class StackSummary(list):
    """The frames a report holds, which is a list of `FrameSummary`."""

    @classmethod
    def from_list(cls, frames):
        summary = cls()
        for f in frames:
            summary.append(FrameSummary(f[0], f[1], f[2]))
        return summary

    def format(self):
        out = []
        for f in self:
            out.append('  File "' + f.filename + '", line ' + str(f.lineno) + ", in " + f.name + NL)
        return out
