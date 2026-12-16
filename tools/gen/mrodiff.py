"""Compare NYXO and CPython on built-in base classes in the MRO.

Every case is emitted as NYXO source, run through both interpreters, and the
stdout compared line by line. CPython is the oracle: any line where the two
disagree is reported with the source that produced it.

Run with:  python tools/gen/mrodiff.py
"""
import subprocess, sys, os, textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"
TMP = os.path.join(ROOT, ".tmp")

def build_cases():
    """(label, source) pairs. Each must print exactly one line."""
    cases = []
    bases = ["list", "dict", "tuple", "str", "bytes", "set", "frozenset", "int", "float"]
    for b in bases:
        cases.append((f"mro<{b}>", f"""
class C({b}): pass
print([c.__name__ for c in C.__mro__])
"""))
        cases.append((f"mro()<{b}>", f"""
class C({b}): pass
print([c.__name__ for c in C.mro()])
"""))
        cases.append((f"sub<{b}>", f"""
class C({b}): pass
class D(C): pass
print([c.__name__ for c in D.__mro__])
"""))
        cases.append((f"issub<{b}>", f"""
BASE = "{b}"
class C({b}): pass
class D(C): pass
inst = D() if BASE in ("list", "dict", "tuple", "str", "bytes", "set", "frozenset") else D(0)
print(issubclass(D, {b}), issubclass(D, C), issubclass(D, object), isinstance(inst, {b}), isinstance(inst, C))
"""))
        cases.append((f"bases<{b}>", f"""
class C({b}): pass
print([c.__name__ for c in C.__bases__])
"""))
    # A built-in base that precedes a Python base: the built-in wins.
    for b in ["list", "dict", "set"]:
        cases.append((f"order<{b}>-first", f"""
class A:
    def probe(self): return "A"
    def zap(self): return "A"
class C({b}, A): pass
print([c.__name__ for c in C.__mro__], hasattr(C, "zap"))
"""))
        cases.append((f"order<{b}>-second", f"""
class A:
    def probe(self): return "A"
class C(A, {b}): pass
print([c.__name__ for c in C.__mro__], C().probe())
"""))
    # Diamond through a built-in.
    cases.append(("diamond", """
class A:
    def who(self): return "A"
class B(A): pass
class C(A): pass
class D(B, C): pass
print([c.__name__ for c in D.__mro__], D().who())
"""))
    cases.append(("diamond-builtin", """
class A:
    def who(self): return "A"
class B(A): pass
class C(list, A): pass
class D(C, B): pass
print([c.__name__ for c in D.__mro__])
"""))
    # Rejecting an inconsistent hierarchy, which CPython refuses outright.
    cases.append(("inconsistent", """
try:
    class X(list, object, list): pass
    print("built")
except TypeError as e:
    print("TypeError")
"""))
    # super() through a Python class that sits behind a built-in base.
    cases.append(("super-behind-builtin", """
class A:
    def tag(self): return "A"
class C(list, A): pass
class D(C):
    def tag(self): return "D" + super().tag()
print([c.__name__ for c in D.__mro__], D().tag())
"""))
    # Method overrides in the subclass still win over the built-in base.
    cases.append(("own-wins", """
class L(list):
    def append(self, x): return "mine"
print(L().append(1), [c.__name__ for c in L.__mro__])
"""))
    # isinstance/issubclass against every built-in, no subclasses.
    cases.append(("plain", """
print([c.__name__ for c in list.__mro__])
print([c.__name__ for c in bool.__mro__])
"""))
    return cases

def run(cases):
    src = []
    for i, (label, body) in enumerate(cases):
        src.append(f"print('#{i} {label}')")
        src.append(textwrap.dedent(body).strip())
    return "\n".join(src) + "\n"

def main():
    cases = build_cases()
    program = run(cases)
    path = os.path.join(TMP, "mrodiff.nyx")
    os.makedirs(TMP, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(program)
    py = subprocess.run([sys.executable, path], capture_output=True, text=True,
                        encoding="utf-8")
    nx = subprocess.run([NYXO, "run", path], capture_output=True, text=True,
                        encoding="utf-8")
    a = py.stdout.replace("\r\n", "\n").splitlines()
    b = nx.stdout.replace("\r\n", "\n").splitlines()
    diffs = 0
    if py.returncode != 0:
        print("CPYTHON FAILED:\n" + py.stderr[:3000]); sys.exit(1)
    if nx.returncode != 0:
        print("NYXO FAILED:\n" + nx.stderr[:3000]); sys.exit(1)
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<missing>"
        y = b[i] if i < len(b) else "<missing>"
        if x != y:
            diffs += 1
            print(f"DIFF line {i}:\n  cpython: {x}\n  nyxo   : {y}")
    print(f"cases: {len(cases)} lines: {len(a)} differences: {diffs}")
    sys.exit(1 if diffs else 0)

main()
