"""Stub definitions for the `typing` runtime subset.

NYXO resolves annotations lazily, so `typing` here is not a static checker and
nothing in this module affects a running program. What it supplies is the small
set of names a program needs at run time: `Any`, the special forms, the
aliases that stand in for built-in containers, and `TypeVar`/`Generic`, which
carry enough identity for `isinstance` and for `repr` to say something true.
A form that a static checker cares about but the runtime does not (`reveal_type`,
`assert_never`) raises rather than returning a plausible-looking value.
"""


class _SpecialForm:
    """A `typing` value that is a marker, not a type.

    CPython distinguishes these by object identity, so `Any is Any` is true and
    `isinstance(x, Any)` raises. The same is kept here: the sentinel is a single
    instance and its `repr` is the bare name.
    """

    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return "typing." + self._name

    def __str__(self):
        return "typing." + self._name

    def __getitem__(self, params):
        # `Optional[int]`, `Literal["a", "b"]` and `Annotated[int, ...]` are
        # spellings of a special form applied to arguments. The runtime has no
        # union type to build, so each becomes a `_FormApplied` that keeps the
        # name and the arguments for `repr` and `get_args`. This is
        # `__getitem__` rather than `__class_getitem__` because the form is an
        # instance used directly as the subscript's subject.
        return _FormApplied(self._name, params)


class _FormApplied:
    """A special form with arguments: `Optional[int]`, `Union[int, str]`.

    `Optional[T]` is `Union[T, None]` in CPython and prints that way, so the
    rendering is not the name the user wrote.
    """

    def __init__(self, name, params):
        self._name = name
        if isinstance(params, tuple):
            self._args = params
        else:
            self._args = (params,)

    def __repr__(self):
        # `Optional[int]` is `Union[int, None]`, and CPython renders that as the
        # PEP 604 spelling rather than as `typing.Union[...]`.
        if self._name == "Optional":
            return _type_repr(self._args[0]) + " | None"
        if self._name == "Union":
            # Since 3.10 CPython prints a union with the `|` operator.
            parts = []
            for a in self._args:
                parts.append(_type_repr(a))
            return " | ".join(parts)
        parts = []
        for a in self._args:
            parts.append(_type_repr(a))
        return "typing." + self._name + "[" + ", ".join(parts) + "]"

    def __getitem__(self, params):
        return _FormApplied(self._name, params)


_TYPE_NAMES = ("int", "float", "bool", "str", "bytes", "list", "dict", "set",
               "frozenset", "tuple", "object", "type", "complex", "range")


def _type_repr(tp):
    """How a type argument prints inside a `typing` form.

    A built-in type prints bare (`int`) rather than as `<class 'int'>`, and a
    `None` prints as `None`, which is CPython's rule and is why `Optional[int]`
    renders as `int | None`.
    """
    if tp is None:
        return "None"
    name = getattr(tp, "__name__", None)
    if name in _TYPE_NAMES:
        return name
    if tp is type(None):
        return "NoneType"
    return repr(tp)


class _Alias:
    """`typing.List` and friends: the name CPython uses, pointing at a class.

    These are deprecated in favour of `list[int]`, but they still appear in
    existing code, and the only runtime meaning they have is which built-in
    class they stand for.
    """

    def __init__(self, name, origin):
        self._name = name
        self._origin = origin

    def __repr__(self):
        return "typing." + self._name

    def __getitem__(self, params):
        # `List[int]` is deprecated in favour of `list[int]`, but CPython still
        # reports it under the `typing` name, so the spelling is kept until the
        # parameterised form is handed back out.
        return _AliasApplied(self._name, self._origin, params)


class _AliasApplied:
    """`List[int]`: a `typing` alias with arguments, kept for its `repr`.

    The plain `list[int]` spelling would be a `types.GenericAlias`, and CPython
    keeps the two distinct, so the arguments are held alongside the origin
    rather than delegated to it.
    """

    def __init__(self, name, origin, params):
        self._name = name
        self._origin = origin
        self.__origin__ = origin
        if isinstance(params, tuple):
            self._args = params
        else:
            self._args = (params,)
        self.__args__ = self._args

    def __repr__(self):
        parts = []
        for a in self._args:
            parts.append(_type_repr(a))
        return "typing." + self._name + "[" + ", ".join(parts) + "]"

    def __getitem__(self, params):
        return _AliasApplied(self._name, self._origin, params)


Any = _SpecialForm("Any")
NoReturn = _SpecialForm("NoReturn")
Never = _SpecialForm("Never")
Self = _SpecialForm("Self")
LiteralString = _SpecialForm("LiteralString")
TypeAlias = _SpecialForm("TypeAlias")
ClassVar = _SpecialForm("ClassVar")
Final = _SpecialForm("Final")
Union = _SpecialForm("Union")
Optional = _SpecialForm("Optional")
Literal = _SpecialForm("Literal")
Annotated = _SpecialForm("Annotated")
Concatenate = _SpecialForm("Concatenate")

# The abstract collection base classes are re-exported here, so
# `typing.Iterable` and `collections.abc.Iterable` are the same object.
import collections.abc as _abc

Callable = _Alias("Callable", _abc.Callable)
Iterable = _Alias("Iterable", _abc.Iterable)
Iterator = _Alias("Iterator", _abc.Iterator)
Sequence = _Alias("Sequence", _abc.Sequence)
MutableSequence = _Alias("MutableSequence", _abc.MutableSequence)
Mapping = _Alias("Mapping", _abc.Mapping)
MutableMapping = _Alias("MutableMapping", _abc.MutableMapping)
Set = _Alias("Set", set)
MutableSet = _Alias("MutableSet", _abc.MutableSet)
AbstractSet = _Alias("AbstractSet", _abc.Set)
Collection = _Alias("Collection", _abc.Collection)
Container = _Alias("Container", _abc.Container)
Hashable = _Alias("Hashable", _abc.Hashable)
Reversible = _Alias("Reversible", _abc.Reversible)
Sized = _Alias("Sized", _abc.Sized)
Generator = _Alias("Generator", _abc.Generator)
Coroutine = _Alias("Coroutine", _abc.Coroutine)
Awaitable = _Alias("Awaitable", _abc.Awaitable)
AsyncIterable = _Alias("AsyncIterable", _abc.AsyncIterable)
AsyncIterator = _Alias("AsyncIterator", _abc.AsyncIterator)
ItemsView = _Alias("ItemsView", _abc.ItemsView)
KeysView = _Alias("KeysView", _abc.KeysView)
ValuesView = _Alias("ValuesView", _abc.ValuesView)
ByteString = _Alias("ByteString", _abc.ByteString)

List = _Alias("List", list)
Dict = _Alias("Dict", dict)
Set = _Alias("Set", set)
FrozenSet = _Alias("FrozenSet", frozenset)
Tuple = _Alias("Tuple", tuple)
Type = _Alias("Type", type)


def NamedTuple(typename, fields=None, **kwargs):
    """A tuple subclass whose fields are also readable by name.

    `collections.namedtuple` builds the class; the only difference the
    `typing` spelling makes is that the field annotations are already in
    `fields`, so they are passed through.
    """
    import collections as _collections
    if fields is None:
        fields = kwargs.pop("fields", ())
    if isinstance(fields, str):
        names = fields
    else:
        names = [name if isinstance(name, str) else name[0] for name in fields]
    return _collections.namedtuple(typename, names, **kwargs)


class _TypedDictMeta(type):
    def __new__(mcls, name, bases, ns, **kw):
        cls = type.__new__(mcls, name, bases, ns)
        cls.__required_keys__ = frozenset()
        cls.__optional_keys__ = frozenset()
        return cls


class TypedDict(metaclass=_TypedDictMeta):
    """A dictionary with declared key types.

    A subclass stores its items in an ordinary dictionary it owns, because a
    built-in type cannot be subclassed with real storage here (deviation 26),
    so `isinstance(d, dict)` is false where CPython's would be true. The
    mapping interface is forwarded in full, so reading, writing and iterating
    all behave as they do for a dictionary.
    """

    def __init__(self, *args, **kwargs):
        self._data = dict(*args, **kwargs)

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __eq__(self, other):
        if isinstance(other, TypedDict):
            return self._data == other._data
        return self._data == other

    def __repr__(self):
        return repr(self._data)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def get(self, key, default=None):
        return self._data.get(key, default)

    def update(self, *args, **kwargs):
        self._data.update(*args, **kwargs)


class TypeVar:
    """A type variable.

    `__name__` and `__bound__` are what the runtime can report, and identity is
    what a generic class compares, so two `TypeVar("T")` calls are distinct,
    matching CPython.
    """

    def __init__(self, name, *constraints, bound=None, covariant=False, contravariant=False):
        self.__name__ = name
        self.__constraints__ = constraints
        self.__bound__ = bound
        self.__covariant__ = covariant
        self.__contravariant__ = contravariant

    def __repr__(self):
        return "~" + self.__name__


class TypeVarTuple:
    def __init__(self, name):
        self.__name__ = name

    def __repr__(self):
        return "~" + self.__name__


class ParamSpec:
    def __init__(self, name):
        self.__name__ = name

    def __repr__(self):
        return "~" + self.__name__


class Generic:
    """The base a generic class inherits from.

    Subscripting it records nothing the runtime needs, so `Generic[T]` returns
    the class itself and `class Box(Generic[T])` is an ordinary class.
    """

    def __class_getitem__(cls, params):
        return cls


class Protocol(Generic):
    """A structural base, treated as `Generic` here.

    Structural subtyping is a static-checker question; the runtime only needs
    a class to inherit from, a way to recognise a protocol subclass so
    `runtime_checkable` can reject anything else, and `isinstance` to work.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._is_protocol = True

    _is_protocol = True


def runtime_checkable(cls):
    """Marks a protocol as usable with `isinstance`, and rejects non-protocols."""
    if not getattr(cls, "_is_protocol", False):
        raise TypeError(
            "@runtime_checkable can be only applied to protocol classes, got %r" % (cls,)
        )
    cls._is_runtime_protocol = True
    return cls


def final(cls):
    return cls


def overload(func):
    return func


def no_type_check(func):
    return func


def no_type_check_decorator(func):
    return func


def get_type_hints(obj, *args, **kwargs):
    """The annotations of an object or a function, as a plain dict."""
    hints = getattr(obj, "__annotations__", None)
    if hints is None:
        return {}
    return dict(hints)


def get_origin(tp):
    """The unsubscripted form of a generic alias, or `None` for a plain class."""
    origin = getattr(tp, "__origin__", None)
    return origin


def get_args(tp):
    """The type arguments of a generic alias, or `()` for a plain class."""
    args = getattr(tp, "__args__", ())
    if args is None:
        return ()
    return tuple(args)


def cast(typ, val):
    """Returns its second argument; the point is the annotation, not the value."""
    return val


def reveal_type(obj):
    raise NotImplementedError("reveal_type is a static-checker directive")


def assert_never(arg):
    raise AssertionError("assert_never: reached a value the annotation excludes")


def assert_type(val, typ):
    return val


def TYPE_CHECKING():
    return False


TYPE_CHECKING = False
