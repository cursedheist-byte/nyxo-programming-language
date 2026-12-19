"""Platform identification.

The values describe the runtime NYXO is running on, not the CPython that
inspired it, so a program that branches on the platform sees the truth. Where a
value cannot be discovered without a system call the runtime does not make, the
field is a documented placeholder rather than a guess.
"""

import os
import sys


def system():
    """The operating system name."""
    if sys.platform == "windows":
        return "Windows"
    if sys.platform.startswith("linux"):
        return "Linux"
    if sys.platform == "darwin":
        return "Darwin"
    return sys.platform


def release():
    """The operating system release, or an empty string when unknown."""
    return ""


def version():
    """The operating system version, or an empty string when unknown."""
    return ""


def machine():
    """The machine type, which is the architecture the runtime was built for."""
    import os as _os

    if _os.name == "nt":
        if sys.maxsize > 2**32:
            return "AMD64"
        return "x86"
    return "x86_64"


def node():
    """The network name of the machine, or an empty string when unknown."""
    return ""


def processor():
    """The processor description, or an empty string when unknown."""
    return machine()


def architecture(executable=None, bits=None, linkage=None):
    """The word size and the executable format."""
    word = "64bit" if sys.maxsize > 2**32 else "32bit"
    if linkage is None:
        linkage = "WindowsPE" if os.name == "nt" else "ELF"
    return word, linkage


def python_version():
    """The version of the language the runtime implements."""
    return ".".join(str(part) for part in sys.version_info[:3])


def python_version_tuple():
    """The version as a three-tuple of strings."""
    return (
        str(sys.version_info[0]),
        str(sys.version_info[1]),
        str(sys.version_info[2]),
    )


def python_implementation():
    """The name of the implementation, which is NYXO, not CPython."""
    return "NYXO"


def python_compiler():
    """The compiler that built the runtime."""
    return "rustc"


def python_build():
    """The build number and date, as two strings."""
    return ("", "")


def python_revision():
    """The source revision, when the build records one."""
    return ""


def python_branch():
    """The source branch, when the build records one."""
    return ""


def uname():
    """The platform fields as a named record."""
    import collections

    Record = collections.namedtuple(
        "uname_result",
        ["system", "node", "release", "version", "machine", "processor"],
    )
    return Record(
        system(),
        node(),
        release(),
        version(),
        machine(),
        processor(),
    )


def platform(aliased=False, terse=False):
    """A single string describing the platform."""
    parts = [system(), release(), version(), machine()]
    text = " ".join(part for part in parts if part)
    if terse:
        return text
    return text + " with " + python_implementation()


def libc_ver(executable=None, lib="", version="", chunksize=0):
    """The C library version, which this runtime does not link against."""
    return ("", "")


def mac_ver(release="", versioninfo=("", "", ""), machine=""):
    """The macOS version, which is empty off macOS."""
    return ("", ("", "", ""), "")


def win32_ver(release="", version="", csd="", ptype=""):
    """The Windows version, which is empty off Windows."""
    return ("", "", "", "")
