"""The import machinery, as a module rather than as syntax.

`import a.b` binds `a` in the caller's namespace and hands back the top-level
package; `importlib.import_module("a.b")` hands back `a.b` itself. This module is
the second form, and everything here delegates to the runtime's own importer so
there is exactly one place that decides what a name means.

A module is a plain dictionary carrying a marker key, so its name is the key the
importer recorded rather than an attribute of a module object. There is no
bytecode and no on-disk layout to describe, so a spec reports a built-in origin
honestly rather than inventing a file path that does not exist.
"""

import sys


def import_module(name, package=None):
    """The module the name denotes, importing it when it is not loaded yet.

    A relative name needs the package to resolve against, which is what a module
    doing its own relative import has to pass.
    """
    if name[:1] == ".":
        if package is None:
            raise TypeError("the 'package' argument is required for a relative import")
        name = _resolve_name(name, package)
    return __import__(name, None, None, ["__name__"])


def _resolve_name(name, package):
    """Expand a relative module name against the package."""
    if name[:1] != ".":
        return name
    dots = 0
    while dots < len(name) and name[dots] == ".":
        dots = dots + 1
    rest = name[dots:]
    parts = package.split(".")
    if dots > 1:
        parts = parts[: len(parts) - (dots - 1)]
    if rest:
        parts.append(rest)
    return ".".join(parts)


def invalidate_caches():
    """Discard any cached finder state.

    Nothing here caches a filesystem lookup, so this is a no-op that exists so a
    caller that invalidates after writing a file still works.
    """
    return None


def reload(module):
    """Reload the module in place, returning it.

    When the importer hands back the same object the caller already holds, the
    module-level state is already fresh. When the source produced a new
    dictionary, its keys are copied over the one the caller has so existing
    references keep seeing the module.
    """
    name = _module_name(module)
    if name is None:
        raise TypeError("module object expected")
    fresh = import_module(name)
    if fresh is module:
        return module
    for key in fresh:
        if key == "__nyx_module__" or key == "__name__":
            continue
        module[key] = fresh[key]
    return module


def _module_name(module):
    """The name a module dictionary records, or None."""
    if not isinstance(module, dict):
        return None
    if "__nyx_module__" not in module:
        return None
    try:
        return module["__name__"]
    except KeyError:
        return None


__all__ = [
    "import_module",
    "invalidate_caches",
    "reload",
]
