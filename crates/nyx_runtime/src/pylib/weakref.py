"""Weak references.

A weak reference points at an object without keeping it alive. This runtime has
no garbage collector that can run user code at collection time, and objects live
until the program ends, so a reference is never cleared here. What the module
still provides is the *identity* contract: `ref(x)()` returns `x`, a reference
compares by referent, hashing follows the referent, and a callback is stored and
reported.

The containers are useful even without collection: a `WeakValueDictionary`
behaves like a dictionary whose values happen to be held elsewhere.
"""


# Every reference ever made, so `getweakrefs` can answer. A real
# implementation would drop an entry when its referent dies; nothing dies in
# this runtime, so the list only grows.
_registry = []


class ReferenceType:
    """A reference to `obj` that can be called to retrieve it."""

    def __init__(self, obj, callback=None):
        self._obj = obj
        self._callback = callback
        # Registering the reference is what makes `getweakrefcount` meaningful;
        # without it the count would always be zero because nothing remembers
        # the references that were made.
        _registry.append(self)

    def __call__(self):
        """The referent, or `None` once it has gone."""
        return self._obj

    def __eq__(self, other):
        if isinstance(other, ReferenceType):
            return self._obj is other._obj
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        # Hashing through `id` gives identity semantics, which is what a weak
        # reference needs: two references to the same object compare equal.
        return id(self._obj)

    def __repr__(self):
        return "<weakref at 0x%x; to '%s'>" % (id(self), type(self._obj).__name__)

    def __str__(self):
        return repr(self)

    def __call_only_alive__(self):
        return True


class ProxyType:
    """A stand-in for `obj` that forwards every attribute to it."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        return getattr(self._obj, name)

    def __setattr__(self, name, value):
        if name == "_obj":
            object.__setattr__(self, name, value)
            return
        setattr(self._obj, name, value)

    def __repr__(self):
        return "<weakproxy at 0x%x to %s at 0x%x>" % (
            id(self),
            type(self._obj).__name__,
            id(self._obj),
        )

    def __eq__(self, other):
        return self._obj == other

    def __hash__(self):
        return id(self._obj)


class CallableProxyType(ProxyType):
    """A proxy for a callable, which forwards the call as well."""

    def __call__(self, *args, **kwargs):
        return self._obj(*args, **kwargs)


class WeakMethod:
    """A weak reference to a bound method, which has no identity of its own."""

    def __init__(self, method, callback=None):
        self._method = method
        self._callback = callback

    def __call__(self):
        """The bound method, or `None` once it has gone."""
        return self._method


def ref(object, callback=None):
    """A weak reference to `object`."""
    return ReferenceType(object, callback)


def proxy(object, callback=None):
    """A proxy that forwards attribute access and assignment to `object`."""
    return ProxyType(object)


def getweakrefcount(object):
    """How many weak references exist to `object`."""
    count = 0
    for entry in _registry:
        if entry._obj is object:
            count = count + 1
    return count


def getweakrefs(object):
    """The weak references to `object`."""
    found = []
    for entry in _registry:
        if entry._obj is object:
            found.append(entry)
    return found


class WeakSet:
    """A set whose members are held weakly."""

    def __init__(self, data=None):
        self._items = []
        if data is not None:
            for item in data:
                self.add(item)

    def add(self, item):
        """Add `item`, keeping one entry per object identity."""
        for existing in self._items:
            if existing is item:
                return
        self._items.append(item)

    def discard(self, item):
        """Remove `item` if present."""
        for index, existing in enumerate(self._items):
            if existing is item:
                del self._items[index]
                return

    def remove(self, item):
        """Remove `item`, raising `KeyError` when absent."""
        for index, existing in enumerate(self._items):
            if existing is item:
                del self._items[index]
                return
        raise KeyError(item)

    def __contains__(self, item):
        for existing in self._items:
            if existing is item:
                return True
        return False

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return "WeakSet(%r)" % (self._items,)


class WeakValueDictionary:
    """A mapping whose values are not kept alive by the mapping."""

    def __init__(self, data=None):
        self._data = {}
        if data is not None:
            for key in data:
                self._data[key] = data[key]

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(list(self._data.keys()))

    def __len__(self):
        return len(self._data)

    def keys(self):
        """The live keys."""
        return list(self._data.keys())

    def values(self):
        """The live values."""
        return list(self._data.values())

    def items(self):
        """The live key/value pairs."""
        return [(k, self._data[k]) for k in self._data]

    def get(self, key, default=None):
        """The value for `key`, or `default`."""
        return self._data.get(key, default)

    def pop(self, key, *args):
        """Remove `key` and return its value."""
        if key in self._data:
            value = self._data[key]
            del self._data[key]
            return value
        if args:
            return args[0]
        raise KeyError(key)

    def setdefault(self, key, default=None):
        """The value for `key`, inserting `default` when absent."""
        if key not in self._data:
            self._data[key] = default
        return self._data[key]

    def popitem(self):
        """Remove and return an arbitrary pair."""
        for key in self._data:
            value = self._data[key]
            del self._data[key]
            return (key, value)
        raise KeyError("popitem(): dictionary is empty")

    def update(self, other=None, **kwargs):
        """Insert every pair from `other` and the keywords."""
        if other is not None:
            for key in other:
                self._data[key] = other[key]
        for key in kwargs:
            self._data[key] = kwargs[key]

    def clear(self):
        """Remove every pair."""
        self._data.clear()

    def copy(self):
        """A new mapping with the same pairs."""
        return WeakValueDictionary(self._data)

    def __repr__(self):
        return "WeakValueDictionary(%r)" % (self._data,)


class WeakKeyDictionary:
    """A mapping whose keys are not kept alive by the mapping."""

    def __init__(self, data=None):
        self._data = {}
        if data is not None:
            for key in data:
                self._data[key] = data[key]

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(list(self._data.keys()))

    def __len__(self):
        return len(self._data)

    def keys(self):
        """The live keys."""
        return list(self._data.keys())

    def values(self):
        """The live values."""
        return list(self._data.values())

    def items(self):
        """The live key/value pairs."""
        return [(k, self._data[k]) for k in self._data]

    def get(self, key, default=None):
        """The value for `key`, or `default`."""
        return self._data.get(key, default)

    def pop(self, key, *args):
        """Remove `key` and return its value."""
        if key in self._data:
            value = self._data[key]
            del self._data[key]
            return value
        if args:
            return args[0]
        raise KeyError(key)

    def setdefault(self, key, default=None):
        """The value for `key`, inserting `default` when absent."""
        if key not in self._data:
            self._data[key] = default
        return self._data[key]

    def clear(self):
        """Remove every pair."""
        self._data.clear()

    def __repr__(self):
        return "WeakKeyDictionary(%r)" % (self._data,)


class finalize:
    """A callable run once its referent is collected.

    Nothing is collected in this runtime, so the callback is stored and the
    object stays callable; calling it explicitly runs the callback, which is what
    a caller that wants an eager cleanup does anyway.
    """

    def __init__(self, obj, func, *args, **kwargs):
        self._obj = obj
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._called = False

    def __call__(self):
        """Run the callback, at most once."""
        if self._called:
            return None
        self._called = True
        return self._func(*self._args, **self._kwargs)

    def __repr__(self):
        return "<finalize object>"


def _remove_dead_weakref(*args):
    return None
