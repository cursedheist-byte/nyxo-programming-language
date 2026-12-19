"""Command-line argument parsing.

A parser is described by adding arguments to it, then asked to parse a list of
strings. The result is a `Namespace` whose attributes are the argument names, so
caller code reads `args.verbose` rather than indexing a dictionary.
"""


class _Suppress:
    """A sentinel meaning the argument is absent unless it appears."""

    def __repr__(self):
        return "SUPPRESS"


SUPPRESS = _Suppress()


class ArgumentError(Exception):
    """Raised when the arguments do not match the parser."""


class ArgumentTypeError(Exception):
    """Raised when a value cannot be converted to the argument's type."""


class Namespace:
    """The parsed arguments, addressed by name."""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __repr__(self):
        parts = []
        for key in self.__dict__:
            parts.append(key + "=" + repr(getattr(self, key)))
        return "Namespace(" + ", ".join(parts) + ")"

    def __eq__(self, other):
        return isinstance(other, Namespace) and self.__dict__ == other.__dict__


class Action:
    """One argument the parser knows how to recognise."""

    def __init__(
        self,
        option_strings,
        dest,
        nargs=None,
        const=None,
        default=None,
        type=None,
        choices=None,
        required=False,
        help=None,
        metavar=None,
        action="store",
    ):
        self.option_strings = option_strings
        self.dest = dest
        self.nargs = nargs
        self.const = const
        self.default = default
        self.type = type
        self.choices = choices
        self.required = required
        self.help = help
        self.metavar = metavar
        self.action = action

    def is_positional(self):
        """Whether this argument is positional, which a leading dash decides."""
        if not self.option_strings:
            return True
        for name in self.option_strings:
            if name.startswith("-"):
                return False
        return True

    def __repr__(self):
        return "Action(" + self.dest + ")"


class _StoreTrue(Action):
    """A flag that is False unless it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "store_true"
        self.default = kwargs.get("default", False)


class _StoreFalse(Action):
    """A flag that is True unless it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "store_false"
        self.default = kwargs.get("default", True)


class _Count(Action):
    """A flag that counts how many times it appears."""

    def __init__(self, option_strings, dest, **kwargs):
        Action.__init__(self, option_strings, dest, **kwargs)
        self.action = "count"
        self.default = kwargs.get("default", None)


_ACTION_TYPES = {
    "store_true": _StoreTrue,
    "store_false": _StoreFalse,
    "count": _Count,
}


class ArgumentParser:
    """A command-line parser.

    Arguments are added with `add_argument`, and the command line is turned into
    a `Namespace` by `parse_args`. A name beginning with `-` is an optional
    argument; anything else is positional.
    """

    def __init__(self, prog=None, usage=None, description=None, **kwargs):
        self.prog = prog if prog is not None else "nyxo"
        self.usage = usage
        self.description = description
        self._actions = []
        self._defaults = {}
        self.add_help = kwargs.get("add_help", True)
        if self.add_help:
            # Help is SUPPRESSed rather than defaulted: a parser that answers
            # `--help` should not add a `help` attribute to every namespace.
            self.add_argument(
                "-h",
                "--help",
                action="store_true",
                default=SUPPRESS,
                help="show this help message and exit",
            )

    def add_argument(self, *names, **kwargs):
        """Register an argument, returning the `Action` that describes it."""
        action = kwargs.pop("action", "store")
        if action in _ACTION_TYPES:
            cls = _ACTION_TYPES[action]
            dest = kwargs.pop("dest", None)
            if dest is None:
                dest = _dest_for(names)
            return self._add(cls(list(names), dest, **kwargs))
        if "dest" in kwargs:
            dest = kwargs.pop("dest")
        elif names and not names[0].startswith("-"):
            dest = names[0]
        else:
            dest = _dest_for(names)
        kwargs["action"] = action
        return self._add(Action(list(names), dest, **kwargs))

    def _add(self, action):
        self._actions.append(action)
        return action

    def add_argument_group(self, *args, **kwargs):
        """A group of arguments, which shares this parser's actions."""
        return self

    def set_defaults(self, **kwargs):
        """Set default values for arguments by name."""
        for key, value in kwargs.items():
            self._defaults[key] = value

    def parse_args(self, args=None, namespace=None):
        """Parse `args`, returning the resulting `Namespace`."""
        if args is None:
            import sys

            args = sys.argv[1:]
        if namespace is None:
            namespace = Namespace()
        # Defaults first, so an argument that never appears still has a value.
        seen = {}
        for action in self._actions:
            value = action.default
            if action.dest in self._defaults:
                value = self._defaults[action.dest]
            if action.action == "count":
                value = 0 if value is None else value
            if value is SUPPRESS:
                # A suppressed argument stays absent until it appears.
                continue
            if value is None and action.nargs in ("*",):
                value = []
            setattr(namespace, action.dest, value)
            seen[action.dest] = False
        positionals = [a for a in self._actions if a.is_positional()]
        index = 0
        positional_index = 0
        while index < len(args):
            token = args[index]
            if token == "--":
                # Everything after a bare `--` is positional.
                index = index + 1
                while index < len(args):
                    self._consume_positional(
                        namespace, positionals, positional_index, args[index]
                    )
                    positional_index = positional_index + 1
                    index = index + 1
                break
            matched = self._find_optional(token)
            if matched is not None:
                action, inline = matched
                if action.action in ("store_true", "store_false"):
                    if action.action == "store_true":
                        setattr(namespace, action.dest, True)
                    else:
                        setattr(namespace, action.dest, False)
                    seen[action.dest] = True
                    index = index + 1
                    continue
                if action.action == "count":
                    current = getattr(namespace, action.dest)
                    if not isinstance(current, int):
                        current = 0
                    setattr(namespace, action.dest, current + 1)
                    seen[action.dest] = True
                    index = index + 1
                    continue
                if inline is not None:
                    raw = inline
                    index = index + 1
                else:
                    if index + 1 >= len(args):
                        self.error("argument " + token + ": expected one argument")
                    raw = args[index + 1]
                    index = index + 2
                setattr(namespace, action.dest, self._convert(action, raw))
                seen[action.dest] = True
                continue
            if token.startswith("-") and token != "-":
                self.error("unrecognized arguments: " + token)
            if (
                positional_index < len(positionals)
                and positionals[positional_index].nargs in ("*", "+")
            ):
                # Stay on the repeatable action so every remaining token is
                # appended to it.
                self._consume_positional(
                    namespace, positionals, positional_index, token
                )
                index = index + 1
                continue
            self._consume_positional(
                namespace, positionals, positional_index, token
            )
            positional_index = positional_index + 1
            index = index + 1
        for action in positionals:
            if action.required and not seen.get(action.dest, False):
                self.error("the following arguments are required: " + action.dest)
        return namespace

    def _consume_positional(self, namespace, positionals, index, token):
        if index >= len(positionals):
            self.error("unrecognized arguments: " + token)
        action = positionals[index]
        if action.nargs in ("*", "+"):
            # A repeatable positional absorbs every remaining token, so its
            # slot is the last one and the index does not advance past it.
            current = getattr(namespace, action.dest, None)
            if not isinstance(current, list):
                current = []
            current.append(self._convert(action, token))
            setattr(namespace, action.dest, current)
            return
        setattr(namespace, action.dest, self._convert(action, token))

    def _find_optional(self, token):
        """The action that matches `token`, and any inline value it carries."""
        for action in self._actions:
            if action.is_positional():
                continue
            if token in action.option_strings:
                return action, None
            # `--name=value` and `-nvalue` both carry their value inline.
            for name in action.option_strings:
                if token.startswith(name + "="):
                    return action, token[len(name) + 1 :]
                # `-n5` is `-n 5`, but only when the remainder looks like a
                # value rather than another flag: `-vh` is two flags, not
                # `-v` with the value `h`.
                if (
                    len(name) == 2
                    and name.startswith("-")
                    and not name.startswith("--")
                    and token.startswith(name)
                    and len(token) > len(name)
                    and action.action == "store"
                    and token[len(name)] not in "-"
                    and not self._is_flag_cluster(token)
                ):
                    return action, token[len(name) :]
        return None

    def _is_flag_cluster(self, token):
        """Whether every character of a short flag names an option."""
        for ch in token[1:]:
            if self._find_exact("-" + ch) is None:
                return False
        return True

    def _find_exact(self, name):
        """The action whose option strings include `name` exactly, if any."""
        for action in self._actions:
            if not action.is_positional() and name in action.option_strings:
                return action
        return None

    def _convert(self, action, raw):
        if action.choices is not None and raw not in action.choices:
            self.error(
                "invalid choice: "
                + repr(raw)
                + " (choose from "
                + ", ".join(repr(c) for c in action.choices)
                + ")"
            )
        if action.type is None:
            return raw
        try:
            return action.type(raw)
        except (ValueError, TypeError) as exc:
            self.error("argument " + action.dest + ": " + str(exc))

    def parse_known_args(self, args=None, namespace=None):
        """Parse the arguments this parser knows, returning the rest."""
        if args is None:
            import sys

            args = sys.argv[1:]
        known = []
        unknown = []
        for token in args:
            if self._find_optional(token) is not None:
                known.append(token)
            elif token.startswith("-") and token != "-":
                unknown.append(token)
            else:
                known.append(token)
        return self.parse_args(known, namespace), unknown

    def error(self, message):
        """Report `message` and exit, as CPython does."""
        import sys

        sys.stderr.write(self.prog + ": error: " + message + "\n")
        raise SystemExit(2)

    def format_help(self):
        """The help text for this parser."""
        lines = []
        if self.usage is not None:
            lines.append("usage: " + self.usage)
        else:
            parts = ["usage:", self.prog]
            for action in self._actions:
                name = action.dest.upper()
                if action.is_positional():
                    parts.append(name)
                else:
                    parts.append("[" + action.option_strings[0] + " " + name + "]")
            lines.append(" ".join(parts))
        if self.description:
            lines.append("")
            lines.append(self.description)
        if self._actions:
            lines.append("")
            for action in self._actions:
                if action.is_positional():
                    label = action.dest
                else:
                    label = ", ".join(action.option_strings)
                text = "  " + label
                if action.help:
                    text = text + "  " + action.help
                lines.append(text)
        return "\n".join(lines) + "\n"

    def print_help(self, file=None):
        """Print the help text to `file`, or to stdout."""
        import sys

        (sys.stdout if file is None else file).write(self.format_help())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _MutuallyExclusiveGroup:
    """A group in which at most one argument may appear."""

    def __init__(self, parser, required=False):
        self._parser = parser
        self.required = required
        self._actions = []

    def add_argument(self, *names, **kwargs):
        action = self._parser.add_argument(*names, **kwargs)
        self._actions.append(action)
        return action


def _strip_prefix(name):
    """The destination name a flag implies, with its dashes removed."""
    stripped = name.lstrip("-")
    return stripped.replace("-", "_")


def _dest_for(names):
    """The destination name a set of option strings implies.

    A long option is preferred over a short one, so `-v, --verbose` stores to
    `verbose`; the short name is a convenience for the caller, not the identity
    of the argument.
    """
    for name in names:
        if name.startswith("--"):
            return _strip_prefix(name)
    for name in names:
        if name.startswith("-"):
            return _strip_prefix(name)
    return names[0]
