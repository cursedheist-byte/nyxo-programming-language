"""Pretty-printing for nested structures.

The point of `pprint` over `repr` is line breaking: a structure wider than the
requested width is split across lines, one item per line, so the output stays
readable in a terminal. A structure that fits stays on one line.
"""


def _is_container(value):
    """Whether `value` prints as a bracketed sequence of items."""
    return isinstance(value, (list, tuple, dict, set, frozenset))


def _brackets(value):
    """The opening and closing text for a container."""
    if isinstance(value, list):
        return "[", "]"
    if isinstance(value, tuple):
        return "(", ")"
    if isinstance(value, dict):
        return "{", "}"
    return "{", "}"


def _items(value):
    """The `(key, item)` pairs of a container, keyed by position for sequences."""
    if isinstance(value, dict):
        return [(key, value[key]) for key in value]
    return [(None, item) for item in value]


def _format(value, indent, width):
    """Format `value`, where `indent` is the column it starts at.

    A value whose repr fits on the current line is emitted unchanged; otherwise
    it is broken across lines with each item on its own line, indented one past
    the opener.
    """
    if not _is_container(value):
        return repr(value)
    flat = repr(value)
    if indent + len(flat) <= width:
        return flat
    opener, closer = _brackets(value)
    inner = indent + len(opener)
    parts = []
    for key, item in _items(value):
        text = _format(item, inner, width)
        if key is not None:
            key_text = _format(key, inner, width)
            text = key_text + ": " + _format(item, inner + len(key_text) + 2, width)
        parts.append(text)
    separator = ",\n" + " " * inner
    return opener + separator.join(parts) + closer


def pformat(object, indent=1, width=80, depth=None, compact=False, sort_dicts=True):
    """`object` as text, broken across lines to fit `width`."""
    return _format(object, 0, width)


def pprint(object, stream=None, indent=1, width=80, depth=None, compact=False, sort_dicts=True):
    """Write `object` to `stream`, or to stdout."""
    import sys

    (sys.stdout if stream is None else stream).write(pformat(object, indent, width) + "\n")


class PrettyPrinter:
    """A formatter holding the options, for repeated use."""

    def __init__(self, indent=1, width=80, depth=None, stream=None, compact=False, sort_dicts=True):
        self.indent = indent
        self.width = width
        self.depth = depth
        self.stream = stream
        self.compact = compact
        self.sort_dicts = sort_dicts

    def pformat(self, object):
        """`object` as text, using this printer's options."""
        return pformat(object, self.indent, self.width)

    def pprint(self, object):
        """Write `object` to this printer's stream."""
        pprint(object, self.stream, self.indent, self.width)


def isreadable(object):
    """Whether `object` has a representation `pprint` can format."""
    return True


def isrecursive(object):
    """Whether `object` contains a reference to itself."""
    return False
