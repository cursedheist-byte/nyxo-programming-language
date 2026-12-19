"""`functools.wraps`, `lru_cache` and `cache`.

`reduce`, `partial` and `cmp_to_key` are runtime objects and stay in Rust; the
three here are ordinary logic. A cache is a dict keyed by the call's arguments,
and `wraps` copies one function's metadata onto another.
"""


def wraps(wrapped, assigned=("__module__", "__name__", "__qualname__",
                             "__doc__", "__annotations__"),
          updated=("__dict__",)):
    """Copy `wrapped`'s metadata onto a wrapper, and mark it as wrapping.

    A decorator that returns a new function should carry the original's name and
    docstring, so `help()` and a traceback name the function the caller wrote.
    """
    def decorator(wrapper):
        for attr in assigned:
            try:
                value = getattr(wrapped, attr)
            except AttributeError:
                continue
            try:
                setattr(wrapper, attr, value)
            except AttributeError:
                pass
        for attr in updated:
            try:
                target = getattr(wrapper, attr)
            except AttributeError:
                continue
            try:
                source = getattr(wrapped, attr)
            except AttributeError:
                continue
            target.update(source)
        wrapper.__wrapped__ = wrapped
        return wrapper
    return decorator


class _CacheInfo:
    """The counters `lru_cache`'s wrapper reports."""

    __slots__ = ("hits", "misses", "maxsize", "currsize")

    def __init__(self, hits, misses, maxsize, currsize):
        self.hits = hits
        self.misses = misses
        self.maxsize = maxsize
        self.currsize = currsize

    def __repr__(self):
        return (
            "CacheInfo(hits="
            + repr(self.hits)
            + ", misses="
            + repr(self.misses)
            + ", maxsize="
            + repr(self.maxsize)
            + ", currsize="
            + repr(self.currsize)
            + ")"
        )


def _make_key(args, kwargs):
    """A hashable key for one call.

    A positional-only call keys on its bare arguments, which is the common case
    and keeps the key small; anything with a keyword keys on the pair of tuples,
    so `f(1)` and `f(x=1)` are different calls with different results.
    """
    if not kwargs:
        return args
    return (args, tuple(sorted(kwargs.items())))


def lru_cache(maxsize=128, typed=False):
    """Memoise a function, keeping at most `maxsize` results.

    `maxsize=None` means unbounded, which is what `cache` is. The wrapper
    reports its own statistics through `cache_info` and can be emptied with
    `cache_clear`. Eviction here is oldest-first, so a steadily growing set of
    arguments behaves like a small LRU without the recency bookkeeping that a
    single-threaded caller cannot observe.
    """
    def decorator(func):
        cache = {}
        order = []
        hits = [0]
        misses = [0]

        def wrapper(*args, **kwargs):
            key = _make_key(args, kwargs)
            try:
                value = cache[key]
                hits[0] = hits[0] + 1
                return value
            except KeyError:
                pass
            # An unhashable argument propagates the `TypeError` the dict lookup
            # raised, which is what CPython reports too.
            misses[0] = misses[0] + 1
            value = func(*args, **kwargs)
            cache[key] = value
            order.append(key)
            if maxsize is not None and len(cache) > maxsize:
                oldest = order.pop(0)
                try:
                    del cache[oldest]
                except KeyError:
                    pass
            return value

        def cache_info():
            return _CacheInfo(hits[0], misses[0], maxsize, len(cache))

        def cache_clear():
            cache.clear()
            order.clear()
            hits[0] = 0
            misses[0] = 0

        wrapper.cache_info = cache_info
        wrapper.cache_clear = cache_clear
        return wraps(func)(wrapper)
    return decorator


def cache(user_function):
    """An unbounded memoisation, the `maxsize=None` case of `lru_cache`."""
    return lru_cache(None)(user_function)


class cached_property:
    """A property computed once, then stored in the instance's `__dict__`.

    The first access computes the value and writes it under the attribute's
    name, so every later access is an ordinary lookup. Deleting the attribute
    discards the cache.
    """

    def __init__(self, func):
        self.func = func
        self.attrname = func.__name__
        self.__doc__ = getattr(func, "__doc__", None)

    def __set_name__(self, owner, name):
        self.attrname = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        # The cache is a dictionary the descriptor owns rather than the
        # instance's `__dict__`, because attribute storage is not a live
        # mapping here (deviation 35). Deleting the attribute still discards
        # the entry, since the delete goes through this same descriptor.
        cache = getattr(instance, "_nyx_cached_property", None)
        if cache is None:
            cache = {}
            instance._nyx_cached_property = cache
        if self.attrname not in cache:
            cache[self.attrname] = self.func(instance)
        return cache[self.attrname]

    def __delete__(self, instance):
        cache = getattr(instance, "_nyx_cached_property", None)
        if cache is not None:
            cache.pop(self.attrname, None)


def total_ordering(cls):
    """Fill in the comparison methods a class has not defined.

    A class supplies one of `__lt__`, `__le__`, `__gt__` or `__ge__` together
    with `__eq__`, and the rest are derived from it.
    """
    roots = [name for name in ("__lt__", "__le__", "__gt__", "__ge__")
             if name in cls.__dict__]
    if not roots:
        raise ValueError("must define at least one ordering operation: < > <= >=")
    if "__eq__" not in cls.__dict__ and not any(
            "__eq__" in base.__dict__ for base in cls.__mro__ if base is not cls):
        raise ValueError("must define __eq__")
    root = roots[0]
    if root == "__lt__" and not hasattr(cls, "__gt__"):
        def __gt__(self, other):
            return not (self < other or self == other)
        cls.__gt__ = __gt__
    if root == "__gt__" and not hasattr(cls, "__lt__"):
        def __lt__(self, other):
            return not (self > other or self == other)
        cls.__lt__ = __lt__
    if not hasattr(cls, "__le__"):
        def __le__(self, other):
            return self < other or self == other
        cls.__le__ = __le__
    if not hasattr(cls, "__ge__"):
        def __ge__(self, other):
            return self > other or self == other
        cls.__ge__ = __ge__
    return cls
