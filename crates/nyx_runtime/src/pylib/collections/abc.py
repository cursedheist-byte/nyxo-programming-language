
class Container:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Iterable(Container):
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Iterator(Iterable):
    pass


class Reversible(Iterable):
    pass


class Sized:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Callable:
    @classmethod
    def __subclasshook__(cls, other):
        return NotImplemented


class Collection(Sized, Iterable, Container):
    pass


class Sequence(Reversible, Collection):
    pass


class MutableSequence(Sequence):
    pass


class Set(Collection):
    pass


class MutableSet(Set):
    pass


class Mapping(Collection):
    pass


class MutableMapping(Mapping):
    pass


class MappingView(Sized):
    pass


class ItemsView(MappingView):
    pass


class KeysView(MappingView):
    pass


class ValuesView(MappingView):
    pass


class Hashable:
    pass


class Awaitable:
    pass


class Coroutine(Awaitable):
    pass


class AsyncIterable:
    pass


class AsyncIterator(AsyncIterable):
    pass


class Generator(Iterator):
    pass


class ByteString(Sequence):
    pass
