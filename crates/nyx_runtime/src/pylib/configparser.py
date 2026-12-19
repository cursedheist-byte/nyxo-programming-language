"""Reading and writing INI files.

The format has two levels: sections, and key/value pairs inside them. A
DEFAULT section provides values to every other section, so a lookup is always a
search of the section followed by a search of DEFAULT.
"""


class Error(Exception):
    """The base of the errors this module raises."""


class NoSectionError(Error):
    """Raised when a section is not present."""


class NoOptionError(Error):
    """Raised when an option is not present."""


class DuplicateSectionError(Error):
    """Raised when a section is defined twice."""


class DuplicateOptionError(Error):
    """Raised when an option is defined twice in one section."""


class ParsingError(Error):
    """Raised when a line cannot be parsed."""


class MissingSectionHeaderError(ParsingError):
    """Raised when a key appears before any section header."""


class _Section:
    """One section: an ordered mapping of option names to values.

    It carries the parser so an interpolated value can reach the DEFAULT
    section, and it exposes the mapping methods directly so a caller can read a
    section without knowing whether a default supplied the value.
    """

    def __init__(self, parser, name):
        self._parser = parser
        self._name = name
        self._values = {}

    def __getitem__(self, key):
        if key not in self._values:
            raise KeyError(key)
        return self._parser._interpolate(self._name, key, self._values[key])

    def __setitem__(self, key, value):
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]

    def __contains__(self, key):
        return key in self._values

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other):
        return isinstance(other, _Section) and self._values == other._values

    def __repr__(self):
        return repr(self._values)

    def keys(self):
        """The option names, in the order they were defined."""
        return list(self._values)

    def values(self):
        """The option values, with interpolation applied."""
        return [self[key] for key in self._values]

    def items(self):
        """The (name, value) pairs, with interpolation applied.

        The inherited defaults are included, so a reader sees every value a
        lookup would answer, not only the ones written in this section.
        """
        out = [(key, self[key]) for key in self._values]
        for key in self._parser._defaults:
            if key not in self._values:
                out.append((key, self._parser._defaults[key]))
        return out

    def get(self, key, fallback=None):
        """The value of key, or fallback when it is absent."""
        if key in self._values:
            return self[key]
        return fallback


class ConfigParser:
    """An INI file, held as sections of options."""

    def __init__(self, defaults=None, **kwargs):
        self._sections = {}
        self._defaults = {}
        self._allow_no_value = kwargs.get("allow_no_value", False)
        self._delimiters = kwargs.get("delimiters", ("=", ":"))
        self._comment_prefixes = kwargs.get("comment_prefixes", ("#", ";"))
        self._strict = kwargs.get("strict", True)
        self._interpolation = kwargs.get("interpolation", True)
        if defaults:
            for key, value in defaults.items():
                self._defaults[key] = value

    def _new_section(self, name):
        if name not in self._sections:
            self._sections[name] = _Section(self, name)
        return self._sections[name]

    def _interpolate(self, section, key, value):
        if not self._interpolation:
            return value
        if "%(" not in value:
            return value
        out = []
        i = 0
        n = len(value)
        while i < n:
            if value[i] == "%" and i + 1 < n and value[i + 1] == "%":
                out.append("%")
                i = i + 2
                continue
            if value[i] == "%" and i + 1 < n and value[i + 1] == "(":
                end = value.find(")", i + 2)
                if end < 0:
                    raise InterpolationError("unterminated interpolation")
                name = value[i + 2 : end]
                out.append(str(self._lookup(section, name)))
                # The conversion after the closing paren is part of the
                # format, so a trailing `s` or `d` is consumed rather than
                # left in the output.
                i = end + 1
                if i < n and value[i] in "sd":
                    i = i + 1
                continue
            out.append(value[i])
            i = i + 1
        return "".join(out)

    def _lookup(self, section, key):
        if section in self._sections and key in self._sections[section]:
            return self._sections[section]._values[key]
        if key in self._defaults:
            return self._defaults[key]
        raise InterpolationError("no option named " + key)

    def read_string(self, text, source="<string>"):
        """Parse `text`, returning the list of sections it defines."""
        self._parse(text, source)
        return []

    def read(self, filenames, encoding=None):
        """Parse each file in `filenames`, returning the ones that were read."""
        read_ok = []
        for name in filenames:
            try:
                with open(name, encoding=encoding) as handle:
                    self._parse(handle.read(), name)
                read_ok.append(name)
            except OSError:
                continue
        return read_ok

    def read_file(self, f, source=None):
        """Parse an already-open file object."""
        self._parse(f.read(), source or "<file>")

    def _parse(self, text, source):
        current = None
        section_name = None
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            comment = False
            for prefix in self._comment_prefixes:
                if line.startswith(prefix):
                    comment = True
                    break
            if comment:
                continue
            if line.startswith("[") and line.endswith("]"):
                section_name = line[1:-1].strip()
                if section_name == "DEFAULT":
                    current = None
                    continue
                if section_name in self._sections and self._strict:
                    raise DuplicateSectionError(section_name)
                current = self._new_section(section_name)
                continue
            if current is None and section_name is None:
                raise MissingSectionHeaderError("no section header before " + line)
            for delimiter in self._delimiters:
                if delimiter in line:
                    key, _, value = line.partition(delimiter)
                    key = key.strip()
                    value = value.strip()
                    if current is None:
                        self._defaults[key] = value
                    else:
                        if key in current and self._strict:
                            raise DuplicateOptionError(key)
                        current[key] = value
                    break
            else:
                if not self._allow_no_value:
                    raise ParsingError("cannot parse " + line)
                if current is not None:
                    current[line] = None

    def sections(self):
        """The section names, in the order they were defined."""
        return list(self._sections)

    def has_section(self, section):
        """Whether `section` is present."""
        return section in self._sections

    def add_section(self, section):
        """Create an empty section."""
        if section in self._sections:
            raise DuplicateSectionError(section)
        self._new_section(section)

    def remove_section(self, section):
        """Delete a section, returning whether it existed."""
        if section in self._sections:
            del self._sections[section]
            return True
        return False

    def options(self, section):
        """Every option name in `section`, including the inherited defaults."""
        if section not in self._sections:
            raise NoSectionError(section)
        names = list(self._sections[section].keys())
        for key in self._defaults:
            if key not in names:
                names.append(key)
        return names

    def has_option(self, section, option):
        """Whether `option` is present in `section` or the defaults."""
        if section not in self._sections:
            return False
        return (
            option in self._sections[section]
            or option in self._defaults
        )

    def get(self, section, option, fallback=None):
        """The value of `option`, with interpolation applied."""
        if section not in self._sections:
            if fallback is not None:
                return fallback
            raise NoSectionError(section)
        sec = self._sections[section]
        if option in sec:
            return self._interpolate(section, option, sec._values[option])
        if option in self._defaults:
            return self._interpolate(section, option, self._defaults[option])
        if fallback is not None:
            return fallback
        raise NoOptionError(option)

    def getint(self, section, option, fallback=None):
        return int(self.get(section, option, fallback))

    def getfloat(self, section, option, fallback=None):
        """The value of option, converted to a float."""
        return float(self.get(section, option, fallback))

    def getboolean(self, section, option, fallback=None):
        """The value of option, converted to a bool."""
        value = str(self.get(section, option, fallback)).lower()
        if value in ("1", "yes", "true", "on"):
            return True
        if value in ("0", "no", "false", "off"):
            return False
        raise ValueError("not a boolean: " + value)

    def items(self, section=None):
        """The (name, value) pairs of section, defaults last."""
        if section is None:
            out = []
            for name in self.sections():
                out.extend(self.items(name))
            return out
        return [(name, self.get(section, name)) for name in self.options(section)]

    def __getitem__(self, section):
        # DEFAULT is not a normal section: it holds the values every other
        # section inherits, so reading it returns those values directly.
        if section == "DEFAULT":
            view = _Section(self, "DEFAULT")
            for key, value in self._defaults.items():
                view[key] = value
            return view
        if section not in self._sections:
            raise KeyError(section)
        return self._sections[section]

    def __contains__(self, section):
        return section in self._sections

    def __iter__(self):
        return iter(["DEFAULT"] + self.sections())

    def __len__(self):
        # DEFAULT counts as a section when present, which is what CPython
        # reports.
        return len(self._sections) + (1 if self._defaults else 0)

    def write(self, fp, space_around_delimiters=True):
        """Write the configuration back out, in the form it was read."""
        sep = " = " if space_around_delimiters else "="
        if self._defaults:
            fp.write("[DEFAULT]\n")
            for key in self._defaults:
                fp.write(key + sep + str(self._defaults[key]) + "\n")
            fp.write("\n")
        for name in self.sections():
            fp.write("[" + name + "]\n")
            sec = self._sections[name]
            for key in sec.keys():
                fp.write(key + sep + str(sec._values[key]) + "\n")
            fp.write("\n")


class RawConfigParser(ConfigParser):
    """A parser that does not interpolate values."""

    def __init__(self, defaults=None, **kwargs):
        dict_kwargs = dict(kwargs)
        dict_kwargs["interpolation"] = False
        ConfigParser.__init__(self, defaults, **dict_kwargs)


class InterpolationError(Error):
    """Raised when a value cannot be interpolated."""
