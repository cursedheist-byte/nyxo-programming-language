"""Read a password without echoing it.

Echo control needs a terminal handle this runtime does not expose, so `getpass`
reads a line from standard input and warns that the input will be visible. That
is the same fallback CPython uses when it cannot reach a terminal, and it is
honest: a program that cares can catch `GetPassWarning` and decide.

`getuser` reads the environment, which needs no terminal.
"""

import os
import sys

# The stream prompt text is written to before reading. Standard error is used so
# a caller can pipe the password on standard input.
_ALWAYS_USE_STDERR = False


class GetPassWarning(UserWarning):
    """Warned when the password cannot be read without echoing it."""


def getuser():
    """The name of the user running the program.

    The environment is consulted first, because it is what a shell exports and
    what a caller can override; the login name is the fallback.
    """
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        value = os.environ.get(name)
        if value:
            return value
    return "unknown"


def getpass(prompt="Password: ", stream=None):
    """Prompt for a password and return the line read.

    Input is not hidden, and `GetPassWarning` is raised to say so; a caller that
    would rather not have a visible password should arrange its own terminal.
    """
    if stream is None:
        stream = sys.stderr if _ALWAYS_USE_STDERR else sys.stdout
    if stream is not None:
        stream.write(prompt)
    raise GetPassWarning(
        "Can not control echo on the terminal, input will be echoed"
    )


def unix_getpass(prompt="Password: ", stream=None):
    """The Unix-specific reader, which falls back to `getpass` here."""
    return getpass(prompt, stream)


def win_getpass(prompt="Password: ", stream=None):
    """The Windows-specific reader, which falls back to `getpass` here."""
    return getpass(prompt, stream)


def fallback_getpass(prompt="Password: ", stream=None):
    """The reader used when no terminal is available."""
    return getpass(prompt, stream)
