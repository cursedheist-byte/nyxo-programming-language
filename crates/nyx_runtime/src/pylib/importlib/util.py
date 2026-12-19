"""Finding and building a module without running it.

A finder answers whether a name can be imported and a spec records what it found.
There is no filesystem search here: a module is built into the runtime, so a spec
reports a built-in origin rather than a path that does not exist.

`spec_from_file_location` builds a spec for an arbitrary file, but this runtime
cannot execute one, so the loader it attaches fails clearly instead of pretending
the file was read.
"""

import importlib
import os
import types


# Four bytes, like CPython's, though nothing here writes or reads a cache file.
MAGIC_NUMBER = b"\x0d\x0d\x0a\x0a"


class Loader:
    """The interface a loader implements."""

    def create_module(self, spec):
        """The module object to fill in, or None for a fresh one."""
        return None

    def exec_module(self, module):
        """Execute the module in place."""
        return None


class ModuleSpec:
    """What a finder found for a name."""

    def __init__(self, name, loader=None, origin=None, is_package=False):
        self.name = name
        self.loader = loader
        self.origin = origin
        self.submodule_search_locations = [] if is_package else None
        self._is_package = is_package
        self._cached = None

    def __repr__(self):
        return "ModuleSpec(name=%r, loader=%r, origin=%r)" % (
            self.name,
            self.loader,
            self.origin,
        )

    @property
    def cached(self):
        """The path of the bytecode cache, which does not exist here."""
        return self._cached

    @property
    def parent(self):
        """The name of the package this module belongs to.

        A package is its own parent, which is the rule CPython uses and the one
        that makes `spec.parent` usable as an import anchor.
        """
        if self.submodule_search_locations is not None:
            return self.name
        return self.name.rpartition(".")[0]

    @property
    def has_location(self):
        """Whether the spec points at a file."""
        return self.origin is not None

    def create_module(self, spec):
        """The module object a loader should fill in."""
        return None

    def exec_module(self, module):
        """Execute the module in place, which needs a loader."""
        if self.loader is None:
            raise ImportError("no loader for " + repr(self.name))
        self.loader.exec_module(module)


class BuiltinImporter:
    """The finder and loader for modules compiled into the runtime."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        """The spec for a built-in module, or None."""
        if not __module_exists__(fullname):
            return None
        return ModuleSpec(fullname, cls, "built-in", False)

    @classmethod
    def find_module(cls, fullname, path=None):
        """The loader for a built-in module, or None."""
        if not __module_exists__(fullname):
            return None
        return cls

    @classmethod
    def create_module(cls, spec):
        """The module this importer produces."""
        return importlib.import_module(spec.name)

    @classmethod
    def exec_module(cls, module):
        """Nothing to do: creating the module already ran it."""
        return None

    @classmethod
    def is_package(cls, fullname):
        """Whether the name is a package, which no built-in module is."""
        return False


class SourceFileLoader(Loader):
    """The loader for a source file, which this runtime cannot execute."""

    def __init__(self, fullname, path):
        self.name = fullname
        self.path = path

    def __repr__(self):
        return "<SourceFileLoader %r %r>" % (self.name, self.path)

    def create_module(self, spec):
        """A source file gets a fresh dictionary, like any module."""
        return None

    def exec_module(self, module):
        """A source file cannot be executed, so this is an honest failure."""
        raise ImportError("loading a source file is not supported")

    def get_filename(self, name=None):
        """The path this loader was built for."""
        return self.path

    def get_source(self, name):
        """The text of the file."""
        handle = open(self.path, "r")
        try:
            return handle.read()
        finally:
            handle.close()


class ExtensionFileLoader(Loader):
    """The loader for a compiled extension, which this runtime cannot load."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """Extensions are not supported, so this is a clear failure."""
        raise ImportError("compiled extensions are not supported")

    def exec_module(self, module):
        """Extensions are not supported, so this is a clear failure."""
        raise ImportError("compiled extensions are not supported")


class SourcelessFileLoader(Loader):
    """The loader for a bytecode-only module, which this runtime cannot load."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """There is no bytecode here, so this is a clear failure."""
        raise ImportError("bytecode is not supported")

    def exec_module(self, module):
        """There is no bytecode here, so this is a clear failure."""
        raise ImportError("bytecode is not supported")


def find_spec(name, package=None):
    """The spec for the name, or None when it cannot be imported."""
    if name[:1] == ".":
        if package is None:
            raise TypeError("the 'package' argument is required for a relative import")
        name = importlib._resolve_name(name, package)
    if not __module_exists__(name):
        return None
    return ModuleSpec(name, BuiltinImporter, "built-in", False)


def module_from_spec(spec):
    """A module built from the spec."""
    if spec.loader is None:
        return importlib.import_module(spec.name)
    module = spec.loader.create_module(spec)
    if module is None:
        module = importlib.import_module(spec.name)
    spec.loader.exec_module(module)
    return module


def spec_from_loader(name, loader, origin=None, is_package=None):
    """A spec for a module the loader provides."""
    if is_package is None:
        is_package = False
    return ModuleSpec(name, loader, origin, is_package)


def spec_from_file_location(name, location, loader=None, submodule_search_locations=None):
    """A spec for a module at the given location.

    Loading a source file from an arbitrary path is not supported, so the loader
    attached here fails clearly rather than pretending the file was read.
    """
    if loader is None:
        loader = SourceFileLoader(name, location)
    is_package = submodule_search_locations is not None
    spec = ModuleSpec(name, loader, location, is_package)
    if is_package:
        spec.submodule_search_locations = submodule_search_locations
    return spec


def _parts(path):
    """The directory and final component of a path, split on the host separator."""
    cut = max(path.rfind("/"), path.rfind("\\"))
    return (path[:cut], path[cut + 1 :]) if cut >= 0 else ("", path)


def _split_source(path):
    """The directory and stem of a source path."""
    head, tail = _parts(path)
    for suffix in (".nyx", ".pyw", ".py"):
        if tail.endswith(suffix):
            return head, tail[: -len(suffix)]
    return head, tail


def cache_from_source(path, debug_override=None, optimization=None):
    """The bytecode path for a source path, which nothing here writes.

    The shape matches CPython's `__pycache__` layout so a caller that reasons
    about cache locations sees what it expects, even though no cache is written.
    """
    head, stem = _split_source(path)
    sep = os.sep
    cache = "__pycache__" if head == "" else head + sep + "__pycache__"
    return cache + sep + stem + ".cpython-314.pyc"


def source_from_cache(path):
    """The source path for a bytecode path."""
    head, tail = _parts(path)
    sep = os.sep
    parent = head.rpartition(sep)[0]
    if head.rpartition(sep)[2] != "__pycache__":
        raise ValueError("__pycache__ not bottom-level directory in " + repr(path))
    stem = tail.split(".")[0]
    if parent == "":
        return stem + ".py"
    return parent + sep + stem + ".py"


def decode_source(source_bytes):
    """The text of a source file, which is always UTF-8 here."""
    return source_bytes.decode("utf-8")


def resolve_name(name, package):
    """Expand a relative module name against the package."""
    return importlib._resolve_name(name, package)


LazyLoader = SourceFileLoader


class _LazyModule:
    """A module whose contents are loaded on first use, which is never here."""

    def __init__(self, loader, module):
        self.loader = loader
        self.module = module


__all__ = [
    "MAGIC_NUMBER",
    "BuiltinImporter",
    "ExtensionFileLoader",
    "LazyLoader",
    "Loader",
    "ModuleSpec",
    "SourceFileLoader",
    "SourcelessFileLoader",
    "cache_from_source",
    "decode_source",
    "find_spec",
    "module_from_spec",
    "resolve_name",
    "source_from_cache",
    "spec_from_file_location",
    "spec_from_loader",
]
