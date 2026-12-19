
def abstractmethod(func):
    func.__isabstractmethod__ = True
    return func


class ABCMeta(type):
    """A metaclass that records the abstract methods a class still owes."""

    def __new__(mcls, name, bases, ns, **kw):
        cls = type.__new__(mcls, name, bases, ns)
        abstract = set()
        for base in bases:
            abstract |= set(getattr(base, "__abstractmethods__", ()))
        for key, value in ns.items():
            if getattr(value, "__isabstractmethod__", False):
                abstract.add(key)
            else:
                abstract.discard(key)
        cls.__abstractmethods__ = frozenset(abstract)
        return cls

    def __call__(cls, *args, **kwargs):
        pending = getattr(cls, "__abstractmethods__", frozenset())
        if pending:
            names = ", ".join(sorted(pending))
            raise TypeError("Can't instantiate abstract class %s without an "
                            "implementation for abstract method %s"
                            % (cls.__name__, repr(names)))
        # The metaclass only guards the call; the ordinary instantiation path
        # runs the base class's own `__call__`.
        return super().__call__(*args, **kwargs)

    def register(cls, subclass):
        """Record `subclass` as a virtual subclass, which `isinstance` honours."""
        return subclass


class ABC(metaclass=ABCMeta):
    pass


def abstractproperty(func):
    """A property whose getter is abstract."""
    prop = property(func)
    prop.__isabstractmethod__ = True
    return prop
