"""`collections`, the container and record types.

`deque`, `OrderedDict` and `defaultdict` were runtime objects that returned a
bare list or dict, so `deque`'s `maxlen` was ignored and `defaultdict`'s factory
never ran: a missing key raised `KeyError` instead of calling it. Those are
correctness bugs, so each is a real class written here, with the storage it
needs and the documented interface on top.

`namedtuple` and `ChainMap` live here too, at the end of the file.
"""


"""`collections`, the container types.

`deque`, `OrderedDict` and `defaultdict` were runtime objects returning a bare
list or dict, so `maxlen` was ignored and `defaultdict`'s factory never ran: a
missing key raised `KeyError` instead of calling it. Those are correctness bugs,
not missing polish, so each is now a real class written here.

Every one of them keeps its storage in an ordinary list or dict and exposes the
documented interface on top. `namedtuple` and `ChainMap` are in the same module
and are defined below.
"""


# ---------------------------------------------------------------------------
# deque
# ---------------------------------------------------------------------------


class deque:
    """A list with fast appends and pops at both ends, and an optional maximum.

    With a `maxlen`, appending past the limit drops the item at the far end,
    which is what makes a deque usable as a bounded history.
    """

    def __init__(self, iterable=None, maxlen=None):
        self._items = []
        self._maxlen = maxlen
        if iterable is not None:
            for item in iterable:
                self.append(item)

    def append(self, item):
        """Add to the right end, dropping the leftmost item if full."""
        self._items.append(item)
        self._trim()

    def appendleft(self, item):
        """Add to the left end, dropping the rightmost item if full."""
        self._items.insert(0, item)
        self._trim_right()

    def _trim(self):
        if self._maxlen is not None:
            while len(self._items) > self._maxlen:
                self._items.pop(0)

    def _trim_right(self):
        if self._maxlen is not None:
            while len(self._items) > self._maxlen:
                self._items.pop()

    def pop(self):
        """Remove and return the rightmost item."""
        if not self._items:
            raise IndexError("pop from an empty deque")
        return self._items.pop()

    def popleft(self):
        """Remove and return the leftmost item."""
        if not self._items:
            raise IndexError("pop from an empty deque")
        return self._items.pop(0)

    def extend(self, iterable):
        for item in iterable:
            self.append(item)

    def extendleft(self, iterable):
        for item in iterable:
            self.appendleft(item)

    def clear(self):
        self._items = []

    def copy(self):
        return type(self)(self._items, self._maxlen)

    def count(self, value):
        total = 0
        for item in self._items:
            if item == value:
                total = total + 1
        return total

    def index(self, value, start=0, stop=None):
        """The position of the first `value`, searched within the slice."""
        end = len(self._items) if stop is None else stop
        position = start
        while position < end and position < len(self._items):
            if self._items[position] == value:
                return position
            position = position + 1
        raise ValueError(repr(value) + " is not in deque")

    def insert(self, position, value):
        if self._maxlen is not None and len(self._items) >= self._maxlen:
            raise IndexError("deque already at its maximum size")
        self._items.insert(position, value)

    def remove(self, value):
        self._items.remove(value)

    def reverse(self):
        self._items.reverse()

    def rotate(self, n=1):
        """Shift items `n` places to the right; a negative `n` shifts left."""
        if not self._items:
            return
        shift = n % len(self._items)
        if shift == 0:
            return
        cut = len(self._items) - shift
        self._items = self._items[cut:] + self._items[:cut]

    @property
    def maxlen(self):
        return self._maxlen

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def __setitem__(self, index, value):
        self._items[index] = value

    def __delitem__(self, index):
        del self._items[index]

    def __contains__(self, value):
        return value in self._items

    def __eq__(self, other):
        if isinstance(other, deque):
            return self._items == other._items
        return NotImplemented

    def __bool__(self):
        return len(self._items) > 0

    def __repr__(self):
        if self._maxlen is None:
            return "deque(" + repr(self._items) + ")"
        return "deque(" + repr(self._items) + ", maxlen=" + repr(self._maxlen) + ")"


# ---------------------------------------------------------------------------
# OrderedDict
# ---------------------------------------------------------------------------


class OrderedDict:
    """A dict that remembers insertion order and can move an entry to the end.

    A plain dict preserves order too, so the difference here is `move_to_end`
    and `popitem(last=...)`, which are what an LRU cache is built from.
    """

    def __init__(self, *args, **kwargs):
        self._keys = []
        self._values = {}
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self[key] = source[key]
            else:
                for pair in source:
                    self[pair[0]] = pair[1]
        for key in kwargs:
            self[key] = kwargs[key]

    def __getitem__(self, key):
        return self._values[key]

    def __setitem__(self, key, value):
        if key not in self._values:
            self._keys.append(key)
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]
        self._keys.remove(key)

    def __contains__(self, key):
        return key in self._values

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __bool__(self):
        return len(self._keys) > 0

    def __eq__(self, other):
        if isinstance(other, OrderedDict):
            return self._keys == other._keys and self._values == other._values
        if hasattr(other, "keys") and hasattr(other, "__getitem__"):
            return self._values == other
        return NotImplemented

    def keys(self):
        return list(self._keys)

    def values(self):
        return [self._values[key] for key in self._keys]

    def items(self):
        return [(key, self._values[key]) for key in self._keys]

    def get(self, key, default=None):
        if key in self._values:
            return self._values[key]
        return default

    def setdefault(self, key, default=None):
        if key in self._values:
            return self._values[key]
        self[key] = default
        return default

    def update(self, *args, **kwargs):
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self[key] = source[key]
            else:
                for pair in source:
                    self[pair[0]] = pair[1]
        for key in kwargs:
            self[key] = kwargs[key]

    def pop(self, key, *default):
        if key in self._values:
            value = self._values[key]
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self, last=True):
        """Remove and return the newest pair, or the oldest when `last` is false."""
        if not self._keys:
            raise KeyError("dictionary is empty")
        key = self._keys[len(self._keys) - 1] if last else self._keys[0]
        value = self._values[key]
        del self[key]
        return (key, value)

    def move_to_end(self, key, last=True):
        """Make `key` the newest entry, which an LRU cache does on every hit."""
        if key not in self._values:
            raise KeyError(key)
        self._keys.remove(key)
        if last:
            self._keys.append(key)
        else:
            self._keys.insert(0, key)

    def clear(self):
        self._keys = []
        self._values = {}

    def copy(self):
        return type(self)(self)

    @classmethod
    def fromkeys(cls, iterable, value=None):
        out = cls()
        for key in iterable:
            out[key] = value
        return out

    def __repr__(self):
        parts = []
        for key in self._keys:
            parts.append(repr(key) + ": " + repr(self._values[key]))
        return "OrderedDict({" + ", ".join(parts) + "})"


# ---------------------------------------------------------------------------
# defaultdict
# ---------------------------------------------------------------------------


class defaultdict:
    """A dict that fills in a missing key by calling `default_factory`.

    This is the behaviour the runtime used to drop: `d["x"]` on a dict with a
    factory returns the factory's value instead of raising `KeyError`.
    """

    def __init__(self, default_factory=None, *args, **kwargs):
        if default_factory is not None and not callable(default_factory):
            raise TypeError("first argument must be callable or None")
        self.default_factory = default_factory
        self._data = {}
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self._data[key] = source[key]
            else:
                for pair in source:
                    self._data[pair[0]] = pair[1]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def __getitem__(self, key):
        if key in self._data:
            return self._data[key]
        if self.default_factory is None:
            raise KeyError(key)
        value = self.default_factory()
        self._data[key] = value
        return value

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __bool__(self):
        return len(self._data) > 0

    def __eq__(self, other):
        if isinstance(other, defaultdict):
            return (
                self.default_factory == other.default_factory
                and self._data == other._data
            )
        if hasattr(other, "keys") and hasattr(other, "__getitem__"):
            return self._data == other
        return NotImplemented

    def keys(self):
        return list(self._data.keys())

    def values(self):
        return list(self._data.values())

    def items(self):
        return list(self._data.items())

    def get(self, key, default=None):
        return self._data.get(key, default)

    def setdefault(self, key, default=None):
        return self._data.setdefault(key, default)

    def update(self, *args, **kwargs):
        for source in args:
            if hasattr(source, "keys"):
                for key in source.keys():
                    self._data[key] = source[key]
            else:
                for pair in source:
                    self._data[pair[0]] = pair[1]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def pop(self, key, *default):
        return self._data.pop(key, *default)

    def popitem(self):
        return self._data.popitem()

    def clear(self):
        self._data = {}

    def copy(self):
        out = type(self)(self.default_factory)
        for key in self._data:
            out[key] = self._data[key]
        return out

    def __missing__(self, key):
        if self.default_factory is None:
            raise KeyError(key)
        return self.default_factory()

    def __repr__(self):
        factory = "None" if self.default_factory is None else repr(self.default_factory)
        return "defaultdict(" + factory + ", " + repr(self._data) + ")"


def namedtuple(typename, field_names, *, rename=False, defaults=None, module=None):
    """Build a tuple subclass with a field for each name.

    The fields may be given as one string with commas or spaces, or as a
    sequence of names. A name starting with an underscore, or a keyword, is
    rejected unless `rename` is set, in which case it becomes `_0`, `_1`, and so
    on.
    """
    if isinstance(field_names, str):
        names = field_names.replace(",", " ").split()
    else:
        names = [str(name) for name in field_names]

    # A renamed field becomes `_N`, which is deliberately not rejected by the
    # underscore rule below, so the substitution is recorded and only the names
    # that were left alone are checked.
    renamed = set()
    if rename:
        adjusted = []
        for index, name in enumerate(names):
            if name.startswith("_") or name in _KEYWORDS:
                adjusted.append("_" + str(index))
                renamed.add("_" + str(index))
            else:
                adjusted.append(name)
        names = adjusted

    seen = set()
    for name in names:
        if name.startswith("_") and name not in renamed:
            raise ValueError(
                "Field names cannot start with an underscore: " + repr(name)
            )
        if name in _KEYWORDS:
            raise ValueError("Field name " + repr(name) + " is a keyword")
        if name in seen:
            raise ValueError("Encountered duplicate field name: " + repr(name))
        seen.add(name)

    if defaults is None:
        defaults = ()

    fields = tuple(names)
    # The number of trailing fields that may be omitted, which is how CPython
    # reports the defaulted tail.
    n_defaults = len(defaults)
    default_values = tuple(defaults)

    class _NamedTuple:
        """A tuple-shaped record.

        CPython subclasses `tuple`; this runtime does not honour `__new__` on a
        built-in base, so the record carries the sequence protocol itself. It
        indexes, iterates and compares like a tuple, and `isinstance(x, tuple)`
        is the one thing it does not satisfy.
        """

        _fields = fields
        _field_defaults = dict(zip(fields[len(fields) - n_defaults:], defaults))
        __match_args__ = fields

        def __init__(self, *args, **kwargs):
            if len(args) > len(fields):
                raise TypeError(
                    typename
                    + "() takes "
                    + str(len(fields) + 1)
                    + " positional arguments but "
                    + str(len(args) + 1)
                    + " were given"
                )
            values = list(args)
            required = len(fields) - n_defaults
            for name in fields[len(values):]:
                if name in kwargs:
                    values.append(kwargs.pop(name))
                elif len(values) >= required:
                    values.append(default_values[len(values) - required])
                else:
                    raise TypeError(
                        typename
                        + "() missing "
                        + str(required - len(values))
                        + " required positional argument(s)"
                    )
            if kwargs:
                for name in kwargs:
                    raise TypeError(
                        typename
                        + "() got an unexpected keyword argument "
                        + repr(name)
                    )
            self._values = tuple(values)

        def __len__(self):
            return len(fields)

        def __getitem__(self, index):
            return self._values[index]

        def __iter__(self):
            return iter(self._values)

        def __eq__(self, other):
            if isinstance(other, _NamedTuple):
                return self._values == other._values
            return self._values == other

        def __ne__(self, other):
            return not self.__eq__(other)

        def __hash__(self):
            return hash(self._values)

        def __lt__(self, other):
            return self._values < _values_of(other)

        def __le__(self, other):
            return self._values <= _values_of(other)

        def __gt__(self, other):
            return self._values > _values_of(other)

        def __ge__(self, other):
            return self._values >= _values_of(other)

        def _asdict(self):
            return dict(zip(fields, self._values))

        def _replace(self, **kwargs):
            values = list(self._values)
            for name in kwargs:
                if name not in fields:
                    raise ValueError("Got unexpected field names: " + repr([name]))
                values[fields.index(name)] = kwargs[name]
            return type(self)(*values)

        def __repr__(self):
            parts = []
            for name in fields:
                parts.append(name + "=" + repr(getattr(self, name)))
            return typename + "(" + ", ".join(parts) + ")"

        def __getnewargs__(self):
            return self._values

    for index, name in enumerate(fields):
        setattr(_NamedTuple, name, _item_property(index))

    _NamedTuple.__module__ = module if module is not None else "__main__"
    return _NamedTuple


def _item_property(index):
    """A read-only descriptor for one field, so `p.x` is `p[index]`."""

    def getter(self):
        return self._values[index]

    return property(getter)


def _values_of(other):
    """The tuple a record compares as, so `p == (1, 2)` works both ways."""
    if hasattr(other, "_values"):
        return other._values
    return other


_KEYWORDS = frozenset(
    (
        "False", "None", "True", "and", "as", "assert", "async", "await",
        "break", "class", "continue", "def", "del", "elif", "else", "except",
        "finally", "for", "from", "global", "if", "import", "in", "is",
        "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
        "while", "with", "yield",
    )
)


class ChainMap:
    """A view over several mappings, searched in order.

    A lookup walks the maps from the front and returns the first hit; a write
    goes to the first map only, so a chain with an empty map in front is a
    cheap way to shadow a mapping without copying it.
    """

    def __init__(self, *maps):
        self.maps = list(maps) if maps else [{}]

    def __len__(self):
        seen = set()
        for mapping in self.maps:
            for key in mapping:
                seen.add(key)
        return len(seen)

    def __getitem__(self, key):
        for mapping in self.maps:
            try:
                return mapping[key]
            except KeyError:
                continue
        raise KeyError(key)

    def __setitem__(self, key, value):
        self.maps[0][key] = value

    def __delitem__(self, key):
        try:
            del self.maps[0][key]
        except KeyError:
            raise KeyError(
                "Key not found in the first mapping: " + repr(key)
            )

    def __contains__(self, key):
        for mapping in self.maps:
            if key in mapping:
                return True
        return False

    def __iter__(self):
        seen = set()
        for mapping in self.maps:
            for key in mapping:
                if key not in seen:
                    seen.add(key)
                    yield key

    def __bool__(self):
        return any(len(mapping) > 0 for mapping in self.maps)

    def __repr__(self):
        return "ChainMap(" + ", ".join(repr(mapping) for mapping in self.maps) + ")"

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return list(iter(self))

    def values(self):
        return [self[key] for key in self]

    def items(self):
        return [(key, self[key]) for key in self]

    def new_child(self, m=None, **kwargs):
        """A chain with a fresh map in front."""
        head = {} if m is None else dict(m)
        for key in kwargs:
            head[key] = kwargs[key]
        return type(self)(head, *self.maps)

    @property
    def parents(self):
        """The chain without its first map, so a lookup skips the shadow."""
        return type(self)(*self.maps[1:])

    def copy(self):
        return type(self)(*[dict(mapping) for mapping in self.maps])

    def fromkeys(self, iterable, value=None):
        return type(self)(dict.fromkeys(iterable, value))

    def __or__(self, other):
        merged = self.copy()
        merged.maps.insert(0, dict(other))
        return merged

    def __ior__(self, other):
        for key in other:
            self[key] = other[key]
        return self
