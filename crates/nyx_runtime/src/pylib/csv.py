"""Reading and writing comma-separated values.

The dialect objects carry the punctuation a format uses, so a caller can pass a
dialect or the individual keywords interchangeably. The reader is an iterator of
rows and the writer emits a row at a time, which is what keeps a large file from
being held in memory.
"""


class Dialect:
    """The punctuation and quoting rules of a CSV variant."""

    delimiter = ","
    quotechar = '"'
    doublequote = True
    skipinitialspace = False
    lineterminator = "\r\n"
    quoting = 0
    escapechar = None


class excel(Dialect):
    """The dialect Excel writes: comma-separated, CRLF line endings."""


class excel_tab(excel):
    """The dialect Excel writes for a tab-separated file."""

    delimiter = "\t"


class unix_dialect(Dialect):
    """The dialect most Unix tools write: comma-separated, LF line endings."""

    lineterminator = "\n"


QUOTE_MINIMAL = 0
QUOTE_ALL = 1
QUOTE_NONNUMERIC = 2
QUOTE_NONE = 3


def _dialect(name):
    return {
        "excel": excel,
        "excel-tab": excel_tab,
        "unix": unix_dialect,
    }[name]


def list_dialects():
    """The names `register_dialect` accepts by default."""
    return ["excel", "excel-tab", "unix"]


_REGISTERED = {}


def register_dialect(name, **kwargs):
    """Record a dialect under `name`."""
    _REGISTERED[name] = kwargs


def unregister_dialect(name):
    """Forget a dialect."""
    del _REGISTERED[name]


class _Settings:
    """The resolved punctuation for one reader or writer."""

    def __init__(self, dialect, kwargs):
        self.delimiter = ","
        self.quotechar = '"'
        self.doublequote = True
        self.skipinitialspace = False
        self.lineterminator = "\r\n"
        self.quoting = QUOTE_MINIMAL
        self.escapechar = None
        if dialect is not None:
            if isinstance(dialect, str):
                if dialect in _REGISTERED:
                    kwargs = dict(_REGISTERED[dialect], **kwargs)
                else:
                    base = _dialect(dialect)
                    for attr in (
                        "delimiter",
                        "quotechar",
                        "doublequote",
                        "skipinitialspace",
                        "lineterminator",
                        "quoting",
                        "escapechar",
                    ):
                        setattr(self, attr, getattr(base, attr))
            else:
                for attr in (
                    "delimiter",
                    "quotechar",
                    "doublequote",
                    "skipinitialspace",
                    "lineterminator",
                    "quoting",
                    "escapechar",
                ):
                    if hasattr(dialect, attr):
                        setattr(self, attr, getattr(dialect, attr))
        for key, value in kwargs.items():
            setattr(self, key, value)


class reader:
    """Iterate the rows of a CSV file.

    A row is a list of strings. A quoted field may contain the delimiter and a
    doubled quote stands for one literal quote, which is the whole of the
    escaping the format has.
    """

    def __init__(self, csvfile, dialect="excel", **kwargs):
        if isinstance(csvfile, str):
            self._lines = csvfile.splitlines(True)
        else:
            self._lines = list(csvfile)
        self._settings = _Settings(dialect, kwargs)
        self._index = 0
        self.line_num = 0

    def __iter__(self):
        return self

    def __next__(self):
        row = self._read_row()
        if row is None:
            raise StopIteration
        return row

    def _read_row(self):
        while self._index < len(self._lines):
            line = self._lines[self._index]
            self._index = self._index + 1
            self.line_num = self._index
            if line == "":
                continue
            return self._parse(line.rstrip("\r\n"))
        return None

    def _parse(self, text):
        delimiter = self._settings.delimiter
        quotechar = self._settings.quotechar
        doublequote = self._settings.doublequote
        skipinitialspace = self._settings.skipinitialspace
        fields = []
        field = []
        i = 0
        n = len(text)
        in_quotes = False
        quoted_field = False
        while i < n:
            ch = text[i]
            if in_quotes:
                if ch == quotechar:
                    if doublequote and i + 1 < n and text[i + 1] == quotechar:
                        field.append(quotechar)
                        i = i + 2
                        continue
                    in_quotes = False
                    i = i + 1
                    continue
                field.append(ch)
                i = i + 1
                continue
            if ch == quotechar and not field:
                in_quotes = True
                quoted_field = True
                i = i + 1
                continue
            if ch == delimiter:
                fields.append("".join(field))
                field = []
                i = i + 1
                if skipinitialspace:
                    while i < n and text[i] == " ":
                        i = i + 1
                continue
            field.append(ch)
            i = i + 1
        fields.append("".join(field))
        if (
            self._settings.quoting == QUOTE_NONNUMERIC
            and not quoted_field
            and len(fields) > 0
        ):
            converted = []
            for value in fields:
                try:
                    converted.append(float(value))
                except ValueError:
                    converted.append(value)
            return converted
        return fields

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class writer:
    """Write rows of a CSV file.

    A field is quoted only when it has to be — when it contains the delimiter, a
    quote, or a newline — unless the dialect asks for everything to be quoted.
    """

    def __init__(self, csvfile, dialect="excel", **kwargs):
        self._file = csvfile
        self._settings = _Settings(dialect, kwargs)

    def _format(self, value):
        text = value if isinstance(value, str) else str(value)
        settings = self._settings
        if settings.quoting == QUOTE_ALL:
            quotechar = settings.quotechar
            return quotechar + text.replace(quotechar, quotechar * 2) + quotechar
        if settings.quoting == QUOTE_NONE:
            return text
        needs = False
        for ch in text:
            if ch in (settings.delimiter, settings.quotechar, "\r", "\n"):
                needs = True
                break
        if not needs:
            return text
        quotechar = settings.quotechar
        return quotechar + text.replace(quotechar, quotechar * 2) + quotechar

    def writerow(self, row):
        """Write one row and return the number of characters written."""
        text = self._settings.delimiter.join(self._format(v) for v in row)
        text = text + self._settings.lineterminator
        self._file.write(text)
        return len(text)

    def writerows(self, rows):
        """Write every row in `rows`."""
        for row in rows:
            self.writerow(row)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DictReader:
    """Read a CSV file whose first row names the columns."""

    def __init__(self, csvfile, fieldnames=None, restkey=None, restval=None, **kwargs):
        self._reader = reader(csvfile, **kwargs)
        self.fieldnames = fieldnames
        self.restkey = restkey
        self.restval = restval
        self._started = False

    def __next__(self):
        if not self._started:
            self._started = True
            if self.fieldnames is None:
                self.fieldnames = next(self._reader)
        row = next(self._reader)
        out = {}
        for i, name in enumerate(self.fieldnames):
            if i < len(row):
                out[name] = row[i]
            else:
                out[name] = self.restval
        if len(row) > len(self.fieldnames):
            extra = row[len(self.fieldnames) :]
            out[self.restkey] = extra
        return out


class DictWriter:
    """Write a CSV file from mappings, using fieldnames as the columns."""

    def __init__(
        self, csvfile, fieldnames, restval="", extrasaction="raise", **kwargs
    ):
        self._writer = writer(csvfile, **kwargs)
        self.fieldnames = fieldnames
        self.restval = restval
        self.extrasaction = extrasaction

    def writeheader(self):
        """Write the column names as the first row."""
        self._writer.writerow(self.fieldnames)

    def writerow(self, rowdict):
        """Write one mapping as a row."""
        values = []
        for name in self.fieldnames:
            if name in rowdict:
                values.append(rowdict[name])
            else:
                values.append(self.restval)
        return self._writer.writerow(values)

    def writerows(self, rowdicts):
        """Write every mapping in rowdicts."""
        for rowdict in rowdicts:
            self.writerow(rowdict)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Error(Exception):
    """The base of the errors this module raises."""
