"""The finders and loaders the import system is built from.

There is no file layout to describe, so the suffix lists name what CPython would
find and nothing is claimed to be executable. Every loader that would need to
read a file says so instead of pretending it succeeded.
"""

from importlib import util

BYTECODE_SUFFIXES = [".pyc"]
SOURCE_SUFFIXES = [".py", ".pyw", ".nyx"]
EXTENSION_SUFFIXES = [".pyd"]

ModuleSpec = util.ModuleSpec
SourceFileLoader = util.SourceFileLoader
ExtensionFileLoader = util.ExtensionFileLoader
SourcelessFileLoader = util.SourcelessFileLoader
BuiltinImporter = util.BuiltinImporter


class FileFinder:
    """A finder that searches a directory, which has nothing to search here."""

    def __init__(self, path, *loader_details):
        self.path = path
        self._details = loader_details

    def __repr__(self):
        return "<FileFinder %r>" % self.path

    def find_spec(self, fullname, target=None):
        """A file finder cannot see any module in this runtime."""
        return None

    def find_module(self, fullname, path=None):
        """A file finder cannot see any module in this runtime."""
        return None

    def invalidate_caches(self):
        """Nothing is cached, so there is nothing to discard."""
        return None


class PathFinder:
    """The finder for the search path, which is empty here."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """No path is searched, so nothing is found."""
        return None


class FrozenImporter:
    """The finder for frozen modules, which this runtime does not have."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """Frozen modules do not exist here, so nothing is found."""
        return None


class WindowsRegistryFinder:
    """The finder for modules registered in the Windows registry."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """The registry is not consulted, so nothing is found."""
        return None


class NamespaceLoader:
    """The loader for a namespace package, which has no contents to load."""

    def __init__(self, name, path=None, path_finder=None):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """A namespace package has no module of its own."""
        return None

    def exec_module(self, module):
        """A namespace package has nothing to execute."""
        return None

    def is_package(self, fullname):
        """A namespace package is a package."""
        return True


class AppleFrameworkLoader:
    """The loader for a macOS framework, which cannot exist here."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def create_module(self, spec):
        """Frameworks are not supported on this platform."""
        raise ImportError("frameworks are not supported")


def all_suffixes():
    """Every suffix the import system understands."""
    return SOURCE_SUFFIXES + BYTECODE_SUFFIXES + EXTENSION_SUFFIXES


__all__ = [
    "BYTECODE_SUFFIXES",
    "BuiltinImporter",
    "EXTENSION_SUFFIXES",
    "ExtensionFileLoader",
    "FileFinder",
    "ModuleSpec",
    "SOURCE_SUFFIXES",
    "SourceFileLoader",
    "SourcelessFileLoader",
    "all_suffixes",
]
