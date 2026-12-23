#!/usr/bin/env python3
"""Differential test for the NYXO `copy` and `copyreg` modules against CPython
3.14.7.

Every probe is an expression; `diffkit.run` wraps each in a `try` and compares
the `repr` of the value, or the exception type when it raises. Identity is
compared through `is` probes so a shallow copy that reuses a member is told
apart from one that duplicates it.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffkit

IMPORTS = "import copy, copyreg, dataclasses"

PRELUDE = """\
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __eq__(self, other):
        return isinstance(other, Point) and (self.x, self.y) == (other.x, other.y)
    def __repr__(self):
        return "Point(%r, %r)" % (self.x, self.y)

class Slot:
    __slots__ = ("a", "b")
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def __repr__(self):
        return "Slot(%r, %r)" % (self.a, self.b)
    def __eq__(self, other):
        return isinstance(other, Slot) and (self.a, self.b) == (other.a, other.b)

class Slotted(Slot):
    __slots__ = ("c",)
    def __init__(self, a, b, c):
        Slot.__init__(self, a, b)
        self.c = c
    def __repr__(self):
        return "Slotted(%r, %r, %r)" % (self.a, self.b, self.c)

class WithCopy:
    def __init__(self, v):
        self.v = v
    def __copy__(self):
        return WithCopy(self.v)

class WithDeepCopy:
    def __init__(self, v):
        self.v = v
    def __deepcopy__(self, memo):
        return WithDeepCopy(copy.deepcopy(self.v, memo))

class WithState:
    def __init__(self, v):
        self.v = v
    def __getstate__(self):
        return {"v": self.v}
    def __setstate__(self, state):
        self.v = state["v"] * 2
    def __eq__(self, other):
        return isinstance(other, WithState) and self.v == other.v
    def __repr__(self):
        return "WithState(%r)" % (self.v,)

class ReduceStr:
    def __reduce__(self):
        return "ReduceStr"

class ReduceTwo:
    def __init__(self, v):
        self.v = v
    def __reduce__(self):
        return (ReduceTwo, (self.v,))
    def __eq__(self, other):
        return isinstance(other, ReduceTwo) and self.v == other.v
    def __repr__(self):
        return "ReduceTwo(%r)" % (self.v,)

class Nested:
    def __init__(self):
        self.items = []

class Lister(list):
    pass

class Dicter(dict):
    pass

class Setter(set):
    pass

@dataclasses.dataclass
class DC:
    a: int
    b: str = "x"

@dataclasses.dataclass(frozen=True)
class FrozenDC:
    a: int
    b: int = 2

class Custom:
    def __init__(self, n):
        self.n = n

def deep(x):
    return copy.deepcopy(x)

def shallow(x):
    return copy.copy(x)

def memo_shared():
    memo = {}
    a = [1]
    b = copy.deepcopy(a, memo)
    c = copy.deepcopy(a, memo)
    return b is c

def self_list():
    x = []
    x.append(x)
    return copy.deepcopy(x)

def self_dict():
    d = {}
    d["k"] = d
    return copy.deepcopy(d)

class SelfRef:
    def __init__(self):
        self.items = []
"""

CASES = [
    # --- copy: atomics ----------------------------------------------------
    'shallow(1)',
    'shallow(None)',
    'shallow(True)',
    'shallow("abc")',
    'shallow(b"abc")',
    'shallow(2.5)',
    'shallow(1 + 2j)',
    'shallow((1, 2))',
    'shallow(frozenset([1, 2]))',
    'shallow(int) is int',
    'shallow(range(3))',
    'shallow(slice(1, 2))',
    'shallow(len) is len',
    'shallow(Ellipsis) is Ellipsis',
    'shallow(NotImplemented) is NotImplemented',
    'shallow(type) is type',
    # --- copy: containers --------------------------------------------------
    'shallow([1, 2])',
    'shallow([[1], 2])[0] is None',
    'shallow({"a": 1})',
    'shallow({1, 2}) == {1, 2}',
    'shallow([])',
    'shallow({})',
    'shallow(set())',
    # A shallow copy shares its members but is a distinct container.
    'shallow([1]).__class__ is list',
    'type(shallow(Lister([1, 2]))).__name__',
    'shallow(Lister([1, 2]))',
    'type(shallow(Dicter(a=1))).__name__',
    'shallow(Dicter(a=1))',
    'type(shallow(Setter([1]))).__name__',
    # --- deepcopy ---------------------------------------------------------
    'deep([1, [2, [3]]])',
    'deep({"a": [1, {"b": 2}]})',
    'deep((1, (2, 3)))',
    'deep({1, 2}) == {1, 2}',
    'deep(frozenset([1]))',
    'deep(1)',
    'deep("s")',
    'deep([[1], [1]])[0] is deep([[1], [1]])[0]',
    'type(deep(Lister([1]))).__name__',
    'deep(Lister([1, [2]]))',
    'type(deep(Dicter(a=1))).__name__',
    'deep(Dicter(a=1))',
    'type(deep(Setter([1]))).__name__',
    # A deep copy of an instance duplicates its attributes.
    'deep(Point(1, Point(2, 3)))',
    'deep(Nested()).items',
    # --- recursion and the memo ------------------------------------------
    '(lambda x: (x.items.append(x), deep(x).items[0] is deep(x).items[0]))(SelfRef())',
    'self_list()[0] is self_list()',
    'self_dict()["k"] is self_dict()["k"]',
    'deep(Point(1, 2)).x',
    'memo_shared()',
    # --- __copy__ / __deepcopy__ / __getstate__ / __setstate__ -----------
    'shallow(WithCopy([1])).v',
    'type(shallow(WithCopy([1]))).__name__',
    'shallow(WithCopy([1])).v is None',
    'deep(WithDeepCopy([1, [2]])).v',
    'shallow(WithCopy(1)) is WithCopy(1)',
    'deep(WithState(3)).v',
    'shallow(WithState(3)).v',
    'deep(WithState(3)) == WithState(3)',
    # The shallow copy of an object whose only protocol is a string
    # `__reduce__` is a fresh instance; its repr carries an address, so the
    # probe asks for identity instead.
    '(lambda o: shallow(o) is not o)(ReduceStr())',
    'type(deep(ReduceStr())).__name__',
    'deep(ReduceTwo([1]))',
    'shallow(ReduceTwo([1])).v',
    # --- __reduce_ex__ protocol routes -----------------------------------
    '(lambda o: o.__reduce_ex__(2)[0].__name__)(Point(1, 2))',
    '(lambda o: o.__reduce_ex__(0)[0].__name__)(Point(1, 2))',
    'Point(1, 2).__reduce_ex__(2)[1]',
    'Point(1, 2).__reduce_ex__(2)[2:]',
    'deep(Point(1, 2))',
    'deep(Slot(1, 2))',
    'deep(Slotted(1, 2, 3))',
    'Slot(1, 2).__reduce_ex__(2)[2]',
    'deep(Slot(1, 2)) == Slot(1, 2)',
    # --- dataclasses ------------------------------------------------------
    'deep(DC(1))',
    'deep(DC(1, [])).b',
    'shallow(DC(1, "y"))',
    'deep(FrozenDC(1))',
    'copy.replace(DC(1), a=5)',
    'copy.replace(FrozenDC(1), b=9)',
    'copy.replace(Point(1, 2), x=9)',
    'copy.replace(1)',
    'copy.replace((1, 2))',
    # --- copyreg ----------------------------------------------------------
    'callable(copyreg._reconstructor)',
    'callable(copyreg.__newobj__)',
    'copyreg.__newobj__(list)',
    'copyreg.__newobj__(Point, 3, 4)',
    'copyreg._reconstructor(Point, object, None)',
    'sorted(copyreg.dispatch_table)[:2]',
    'copyreg.pickle(complex, lambda c: (complex, (c.real, c.imag)))',
    'complex in copyreg.dispatch_table',
    'copyreg._slotnames(Slot)',
    'sorted(copyreg._slotnames(Slotted))',
    'copyreg._slotnames(Point)',
    # --- error paths ------------------------------------------------------
    'shallow(lambda: 1) is not None',
    'deep(open)',
    'hasattr(copy, "Error"), issubclass(copy.Error, Exception)',
    'deep(type(None))',
    'copy.replace(DC(1), zz=1)',
]


def main():
    return diffkit.run(
        "copy",
        IMPORTS,
        CASES,
        PRELUDE,
        verbose="-v" in sys.argv,
    )


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
