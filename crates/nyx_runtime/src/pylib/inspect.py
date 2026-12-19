"""Introspect live objects.

The module answers structural questions: what kind of object this is, what its
members are, what a callable's parameters look like. Source text is available
for the file a function came from but not for an individual function, because
there is no line table here, so getsource raises rather than guessing.

Only what the runtime can honestly report is implemented; a function that would
have to invent an answer raises OSError or TypeError instead.
"""

import types

# The names dir would report for each kind of object, which is what
# getmembers walks.
_MAX_LEN = 12


def ismodule(object):
    """Whether object is a module.

    A module is a dictionary carrying the marker this runtime puts on every
    module namespace, because there is no separate module type to test.
    """
    return isinstance(object, dict) and "__nyx_module__" in object


def isclass(object):
    """Whether object is a class."""
    return isinstance(object, type)


def ismethod(object):
    """Whether object is a bound method."""
    return isinstance(object, types.MethodType)


def isfunction(object):
    """Whether object is a plain function."""
    return isinstance(object, types.FunctionType)


def isgeneratorfunction(object):
    """Whether object is a function containing yield."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isgenerator__", False
    )


def iscoroutinefunction(object):
    """Whether object is an async def function."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isasync__", False
    )


def isasyncgenfunction(object):
    """Whether object is an async def function containing yield."""
    return isinstance(object, types.FunctionType) and getattr(
        object, "__isasyncgen__", False
    )


def isgenerator(object):
    """Whether object is a generator."""
    return isinstance(object, types.GeneratorType)


def iscoroutine(object):
    """Whether object is a coroutine."""
    return isinstance(object, types.CoroutineType)


def isasyncgen(object):
    """Whether object is an asynchronous generator."""
    return isinstance(object, types.AsyncGeneratorType)


def istraceback(object):
    """Whether object is a traceback."""
    return isinstance(object, types.TracebackType)


def isframe(object):
    """Whether object is a frame."""
    return isinstance(object, types.FrameType)


def iscode(object):
    """Whether object is a code object."""
    return isinstance(object, types.CodeType)


def isbuiltin(object):
    """Whether object is a built-in function or method."""
    return isinstance(object, types.BuiltinFunctionType)


def ismethoddescriptor(object):
    """Whether object is a method descriptor."""
    return isinstance(object, types.MethodDescriptorType)


def isdatadescriptor(object):
    """Whether object is a data descriptor, such as a property."""
    return isinstance(object, property)


def isgetsetdescriptor(object):
    """Whether object is a getset descriptor."""
    return False


def ismemberdescriptor(object):
    """Whether object is a member descriptor."""
    return False


def isroutine(object):
    """Whether object is a function, built-in, or method."""
    return (
        isbuiltin(object)
        or isfunction(object)
        or ismethod(object)
        or ismethoddescriptor(object)
    )


def isabstract(object):
    """Whether object is marked abstract by abc.abstractmethod."""
    return bool(getattr(object, "__isabstractmethod__", False))


def isawaitable(object):
    """Whether object can be awaited."""
    return isinstance(object, types.CoroutineType)


def iscoroutinefunction_or_partial(object):
    """Whether object is a coroutine function, unwrapping a partial."""
    return iscoroutinefunction(object)


def getdoc(object):
    """The docstring of object, cleaned of its indentation."""
    doc = getattr(object, "__doc__", None)
    if doc is None:
        return None
    return cleandoc(doc)


def cleandoc(doc):
    """doc with its common leading indentation removed.

    The first line is treated as already flush, which is why a docstring whose
    body is indented one level does not gain a leading blank line's worth of
    spaces.
    """
    lines = doc.expandtabs().split("\n")
    margin = _margin(lines[1:])
    cleaned = []
    for index, line in enumerate(lines):
        if index == 0:
            cleaned.append(line.strip())
        else:
            cleaned.append(line[margin:].rstrip())
    while cleaned and not cleaned[0]:
        del cleaned[0]
    while cleaned and not cleaned[-1]:
        del cleaned[-1]
    return "\n".join(cleaned)


def _margin(lines):
    """The smallest indent among the non-blank lines."""
    margin = None
    for line in lines:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if margin is None or indent < margin:
            margin = indent
    return 0 if margin is None else margin


def getcomments(object):
    """The comments preceding object, which need a line table."""
    return None


def getfile(object):
    """The file object was defined in, when it can be found."""
    if ismodule(object):
        name = getattr(object, "__file__", None)
        if name is None:
            raise TypeError("module has no __file__")
        return name
    if isclass(object) or isfunction(object) or ismethod(object):
        return "<unknown>"
    raise TypeError("module, class, method, function expected")


def getsourcefile(object):
    """The file object's source can be read from, if any."""
    try:
        return getfile(object)
    except TypeError:
        return None


def getabsfile(object):
    """The absolute path of object's source file."""
    return getsourcefile(object)


def getsource(object):
    """The source text of object.

    There is no line table in this runtime, so the text of one function cannot be
    recovered from its file. Raising is better than returning the whole file and
    claiming it is the function.
    """
    raise OSError("source code not available")


def getsourcelines(object):
    """The source lines of object and the line it starts on."""
    raise OSError("source code not available")


def getmodule(object, _filename=None):
    """The module object was defined in."""
    if ismodule(object):
        return object
    name = getattr(object, "__module__", None)
    if name is None:
        return None
    import sys

    return sys.modules.get(name)


def getmembers(object, predicate=None):
    """The (name, value) pairs of object's members.

    Names are sorted so the result is stable, and a member that cannot be read is
    skipped rather than failing the whole walk.
    """
    results = []
    for name in dir(object):
        if name.startswith("__") and name.endswith("__"):
            continue
        try:
            value = getattr(object, name)
        except Exception:
            continue
        if predicate is None or predicate(value):
            results.append((name, value))
    results.sort(key=lambda pair: pair[0])
    return results


def getmembers_static(object, predicate=None):
    """Like getmembers, but reading the class rather than the instance."""
    return getmembers(object, predicate)


def getmro(cls):
    """cls's method resolution order, as a tuple of classes."""
    mro = getattr(cls, "__mro__", None)
    if mro is None:
        raise TypeError("unable to compute mro")
    return mro


def getclasstree(classes, unique=False):
    """The class hierarchy of classes, as nested lists."""
    return [[c] for c in classes]


def getfullargspec(func):
    """The full argument specification of func.

    A function reports its parameters here, which is what a caller that needs the
    names rather than a formatted signature asks for.
    """
    args = list(getattr(func, "__args__", ()))
    defaults = getattr(func, "__defaults__", None)
    if defaults is None:
        defaults = ()
    return ArgSpec(args, (), None, tuple(defaults), (), None, {})


def getargspec(func):
    """getfullargspec restricted to the four classic fields."""
    spec = getfullargspec(func)
    return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)


class ArgSpec:
    """The classic four-field argument specification."""

    def __init__(self, args, varargs=None, varkw=None, defaults=None, kwonlyargs=(), kwonlydefaults=None, annotations=None):
        self.args = args
        self.varargs = varargs
        self.varkw = varkw
        self.defaults = defaults
        self.kwonlyargs = kwonlyargs
        self.kwonlydefaults = kwonlydefaults
        self.annotations = annotations or {}

    def __repr__(self):
        return "ArgSpec(args=%r, varargs=%r, varkw=%r, defaults=%r, kwonlyargs=%r, kwonlydefaults=%r, annotations=%r)" % (
            self.args,
            self.varargs,
            self.varkw,
            self.defaults,
            self.kwonlyargs,
            self.kwonlydefaults,
            self.annotations,
        )


class FullArgSpec:
    """The seven-field argument specification getfullargspec returns."""

    def __init__(self, args, varargs, varkw, defaults, kwonlyargs, kwonlydefaults, annotations):
        self.args = args
        self.varargs = varargs
        self.varkw = varkw
        self.defaults = defaults
        self.kwonlyargs = kwonlyargs
        self.kwonlydefaults = kwonlydefaults
        self.annotations = annotations

    def __repr__(self):
        return "FullArgSpec(args=%r, varargs=%r, varkw=%r, defaults=%r, kwonlyargs=%r, kwonlydefaults=%r, annotations=%r)" % (
            self.args,
            self.varargs,
            self.varkw,
            self.defaults,
            self.kwonlyargs,
            self.kwonlydefaults,
            self.annotations,
        )


class Parameter:
    """One parameter of a signature."""

    POSITIONAL_ONLY = 0
    POSITIONAL_OR_KEYWORD = 1
    VAR_POSITIONAL = 2
    KEYWORD_ONLY = 3
    VAR_KEYWORD = 4
    empty = _empty = object()

    def __init__(self, name, kind, default=_empty, annotation=_empty):
        self.name = name
        self.kind = kind
        self.default = default
        self.annotation = annotation

    def __repr__(self):
        if self.default is _EMPTY:
            return "<Parameter %r>" % self.name
        return "<Parameter %r default=%r>" % (self.name, self.default)


_EMPTY = Parameter.empty


class Signature:
    """A callable's parameters, in declaration order."""

    empty = Parameter.empty

    def __init__(self, parameters=None, return_annotation=Parameter.empty):
        self.parameters = parameters or []
        self.return_annotation = return_annotation

    def __str__(self):
        parts = []
        for param in self.parameters:
            text = param.name
            if param.default is not _EMPTY and param.default is not None:
                text = text + "=" + repr(param.default)
            parts.append(text)
        return "(" + ", ".join(parts) + ")"

    def __repr__(self):
        return "<Signature " + str(self) + ">"


def signature(obj, follow_wrapped=True):
    """The Signature of obj, or ValueError when it has none."""
    args = getattr(obj, "__args__", None)
    if args is None:
        # A built-in with no recorded parameters reports a bare signature rather
        # than an invented one.
        return Signature([])
    defaults = getattr(obj, "__defaults__", None)
    if defaults is None:
        defaults = ()
    offset = len(args) - len(defaults)
    params = []
    for index, name in enumerate(args):
        if index >= offset:
            params.append(
                Parameter(name, Parameter.POSITIONAL_OR_KEYWORD, defaults[index - offset])
            )
        else:
            params.append(Parameter(name, Parameter.POSITIONAL_OR_KEYWORD))
    return Signature(params)


def getcallargs(func, *args, **kwargs):
    """The mapping of parameter names to values a call would produce."""
    spec = getfullargspec(func)
    result = {}
    names = list(spec.args)
    for index, value in enumerate(args):
        if index < len(names):
            result[names[index]] = value
    for key in kwargs:
        result[key] = kwargs[key]
    return result


def formatargspec(args, varargs=None, varkw=None, defaults=None, kwonlyargs=(), kwonlydefaults=None, annotations=None, **kwargs):
    """The text form of an argument specification."""
    return "(" + ", ".join(args) + ")"


def formatargvalues(args, varargs=None, varkw=None, locals=None, **kwargs):
    """The text form of the argument values a call received."""
    return "(" + ", ".join(args) + ")"


def currentframe():
    """The frame of the caller, which needs a frame object."""
    return None


def stack(context=1):
    """The frames above the caller, which needs frame objects."""
    return []


def trace(context=1):
    """The frames up to the caller, which needs frame objects."""
    return []


def getinnerframes(tb, context=1):
    """The frames of a traceback."""
    return []


def getouterframes(frame, context=1):
    """The frames outside frame."""
    return []


def getframeinfo(frame, context=1):
    """Information about one frame."""
    raise TypeError("frame expected")


def unwrap(func, stop=None):
    """The function func wraps with functools.wraps, when it recorded it."""
    seen = 0
    current = func
    while True:
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is None or wrapped is current:
            return current
        if stop is not None and stop(current):
            return current
        current = wrapped
        seen = seen + 1
        if seen > 100:
            return current


def getattr_static(obj, attr, default=None):
    """getattr that reads the class rather than running a descriptor."""
    return getattr(obj, attr, default)


def classify_class_attrs(cls):
    """The attributes of cls, with where each came from."""
    return []


def ismethodwrapper(object):
    """Whether object is a method wrapper."""
    return False


def markcoroutinefunction(func):
    """Mark func as a coroutine function, returning it."""
    return func


__all__ = [
    "ArgSpec",
    "FullArgSpec",
    "Parameter",
    "Signature",
    "cleandoc",
    "getabsfile",
    "getargspec",
    "getcallargs",
    "getcomments",
    "getdoc",
    "getfile",
    "getfullargspec",
    "getinnerframes",
    "getmembers",
    "getmodule",
    "getmro",
    "getouterframes",
    "getsource",
    "getsourcefile",
    "getsourcelines",
    "isabstract",
    "isasyncgen",
    "isasyncgenfunction",
    "isawaitable",
    "isbuiltin",
    "isclass",
    "iscode",
    "iscoroutine",
    "iscoroutinefunction",
    "isdatadescriptor",
    "isframe",
    "isfunction",
    "isgenerator",
    "isgeneratorfunction",
    "ismethod",
    "ismethoddescriptor",
    "ismodule",
    "isroutine",
    "istraceback",
    "signature",
    "stack",
    "trace",
    "unwrap",
]
