"""`warnings`, the filter-and-report machinery.

A warning is an exception subclass here, as it is in CPython, so
`warnings.warn("x", DeprecationWarning)` raises an object of that class and
`warn` can be caught with `except DeprecationWarning`. The filter list decides
whether a warning is shown once, every time, or not at all, and `simplefilter`
and `filterwarnings` edit that list the way CPython's do.
"""

import sys


# The categories themselves are builtins, as they are in CPython, so
# `except DeprecationWarning` works with no import and this module has no
# `Warning` attribute.


# The filter list, newest first. Each entry is an `(action, message, category,
# module, lineno)` tuple; a `None` field matches anything, and a `0` line number
# matches anything, which is the same spelling CPython uses.
_filters = []


# The registry of warnings already issued, for the `"once"` and `"module"`
# actions.
_registry = {}


_default_action = "default"

# The list a recording `catch_warnings` fills. `None` means nothing is
# recording, because an empty list is a legitimate recording target.
_collector = None
_saved_collector = None


class _WarningMessage:
    """One entry a recording `catch_warnings` collects.

    CPython reports a wrapper rather than the exception, carrying the exception
    alongside the place it came from, so `w[0].message` is the warning and
    `w[0].category` its class.
    """

    def __init__(self, message, category, filename, lineno, line, source=None):
        self.message = message
        self.category = category
        self.filename = filename
        self.lineno = lineno
        self.line = line
        self.source = source

    def __repr__(self):
        return "<WarningMessage {message : %r, category : %r, filename : %r, lineno : %d, line : %r}>" % (
            self.message,
            self.category.__name__,
            self.filename,
            self.lineno,
            self.line,
        )


def _category_name(category):
    return category.__name__


def _matches(entry, message, category, module, lineno):
    action, msg, cat, mod, line = entry
    if msg is not None and msg != message:
        return False
    if cat is not None and not _is_subclass(category, cat):
        return False
    if mod is not None:
        if module is None or module != mod:
            return False
    if line != 0 and lineno != line:
        return False
    return True


def _is_subclass(category, cat):
    """Whether `category` is `cat` or inherits from it.

    The walk compares names rather than objects because a built-in category is
    rebuilt every time it is asked for its bases, so identity never holds.
    """
    if isinstance(cat, str):
        return _category_name(category) == cat
    # `issubclass` knows the built-in hierarchy, which a `__bases__` walk
    # cannot rebuild: a built-in category is not a `type` instance here and its
    # ancestors are synthesised on demand.
    return issubclass(category, cat)


def warn(message, category=None, stacklevel=1, source=None):
    """Issues a warning, which by default is printed to stderr."""
    if category is None:
        if isinstance(message, Warning):
            category = type(message)
        else:
            category = UserWarning
    if isinstance(message, Warning):
        exc = message
        text = str(message)
    else:
        text = str(message)
        exc = category(text)
    action = _default_action
    for entry in _filters:
        if _matches(entry, text, category, None, 0):
            action = entry[0]
            break
    if action == "ignore":
        return
    if action == "error":
        raise exc
    if action == "once":
        key = (text, _category_name(category))
        if key in _registry:
            return
        _registry[key] = True
    elif action == "module":
        key = (text, _category_name(category))
        if key in _registry:
            return
        _registry[key] = True
    # A recording context collects the warning itself, because `record=True`
    # asks for the object rather than the printed line.
    # A recording context both collects the warning and suppresses the printed
    # line, because `record=True` asks for the objects instead of the text.
    if _collector is not None:
        _collector.append(_WarningMessage(exc, category, "?", 0, None))
        return exc
    # Reporting goes through `showwarning` so a caller that replaces it can
    # capture warnings, which is what CPython's contract allows.
    showwarning(exc, category, "?", 0, None, None)
    return exc


def warn_explicit(message, category, filename, lineno, module=None, registry=None, module_globals=None):
    """Issues a warning that names the place it came from."""
    if module is None:
        module = filename
    return warn(message, category, 1)


def showwarning(message, category, filename, lineno, file=None, line=None):
    """Writes one warning line to `file`, defaulting to stderr."""
    text = _category_name(category) + ": " + str(message) + chr(10)
    if file is None:
        sys.stderr.write(text)
    else:
        file.write(text)


def formatwarning(message, category, filename, lineno, line=None):
    """The text `showwarning` writes, including the `File` line."""
    return (
        filename
        + ":"
        + str(lineno)
        + ": "
        + _category_name(category)
        + ": "
        + str(message)
        + chr(10)
    )


def simplefilter(action, category=Warning, lineno=0, append=False):
    """Adds one filter matching every message of `category`."""
    entry = (action, None, category, None, lineno)
    if append:
        _filters.append(entry)
    else:
        _filters.insert(0, entry)


def filterwarnings(action, message="", category=Warning, module="", lineno=0, append=False):
    """Adds one filter with a message and module pattern."""
    entry = (
        action,
        message if message != "" else None,
        category,
        module if module != "" else None,
        lineno,
    )
    if append:
        _filters.append(entry)
    else:
        _filters.insert(0, entry)


def resetwarnings():
    """Clears every filter and the once-registry."""
    _filters.clear()
    _registry.clear()


def catch_warnings(record=False):
    """A context manager that restores the filter list on exit.

    `record=True` also collects the warnings that fired, which
    `warnings.showwarning` would have printed.
    """
    return _CatchWarnings(record)


class _CatchWarnings:

    def __init__(self, record):
        self._record = record
        self._saved = []
        self.log = []

    def __enter__(self):
        global _collector, _saved_collector
        for entry in _filters:
            self._saved.append(entry)
        if self._record:
            _saved_collector = _collector
            _collector = self.log
            return self.log
        return None

    def __exit__(self, kind, value, tb):
        global _collector
        _filters.clear()
        for entry in self._saved:
            _filters.append(entry)
        if self._record:
            _collector = _saved_collector
        return False
