"""`logging`, the level filter and record formatting.

A logger holds a level, a list of handlers and a name. A record travels from
`logger.info(...)` through the level check to every handler, each of which
formats it and writes it to its stream. The module-level functions delegate to a
root logger, which is why `basicConfig()` configures everything at once.
"""

import sys
import time


CRITICAL = 50
FATAL = CRITICAL
ERROR = 40
WARNING = 30
WARN = WARNING
INFO = 20
DEBUG = 10
NOTSET = 0


_levelToName = {
    CRITICAL: "CRITICAL",
    ERROR: "ERROR",
    WARNING: "WARNING",
    INFO: "INFO",
    DEBUG: "DEBUG",
    NOTSET: "NOTSET",
}

_nameToLevel = {
    "CRITICAL": CRITICAL,
    "FATAL": CRITICAL,
    "ERROR": ERROR,
    "WARN": WARNING,
    "WARNING": WARNING,
    "INFO": INFO,
    "DEBUG": DEBUG,
    "NOTSET": NOTSET,
}


def getLevelName(level):
    """The name for a level number, or `Level <n>` when it has none."""
    if isinstance(level, str):
        return _nameToLevel.get(level, "Level " + level)
    found = _levelToName.get(level)
    if found is None:
        return "Level " + str(level)
    return found


def addLevelName(level, levelName):
    """Registers a name for a custom level."""
    _levelToName[level] = levelName
    _nameToLevel[levelName] = level


def _coerce_level(level):
    """A level is a number or one of the documented names."""
    if isinstance(level, str):
        return _nameToLevel.get(level, NOTSET)
    return level


class LogRecord:
    """One event: its message, level, logger name and arguments."""

    def __init__(self, name, level, pathname, lineno, msg, args, exc_info, func=None, sinfo=None):
        self.name = name
        self.levelno = level
        self.levelname = getLevelName(level)
        self.pathname = pathname
        self.filename = pathname.rsplit("/", 1)[-1]
        self.lineno = lineno
        self.funcName = func
        self.msg = msg
        self.args = args
        self.exc_info = exc_info
        self.created = time.time()
        self.threadName = "MainThread"
        self.processName = "MainProcess"

    def getMessage(self):
        """`msg` with `%`-style arguments applied, as `record.msg % record.args`."""
        text = str(self.msg)
        if self.args:
            try:
                return text % self.args
            except TypeError:
                return text
        return text


class Formatter:
    """Turns a record into text using `%`-style fields.

    The fields are the ones CPython documents: `%(name)s`, `%(levelname)s`,
    `%(message)s`, `%(asctime)s`, and the rest of the record's attributes.
    """

    def __init__(self, fmt=None, datefmt=None, style="%"):
        if fmt is None:
            fmt = "%(levelname)s:%(name)s:%(message)s"
        self._fmt = fmt
        self.datefmt = datefmt
        self._style = style

    def formatTime(self, record, datefmt=None):
        """`2026-01-02 03:04:05,678`, or `datefmt` if given."""
        stamp = time.localtime(record.created)
        if datefmt is not None:
            return time.strftime(datefmt, stamp)
        year, month, day, hour, minute, second = stamp[:6]
        millis = int((record.created - int(record.created)) * 1000)
        return (
            str(year)
            + "-"
            + str(month).rjust(2, "0")
            + "-"
            + str(day).rjust(2, "0")
            + " "
            + str(hour).rjust(2, "0")
            + ":"
            + str(minute).rjust(2, "0")
            + ":"
            + str(second).rjust(2, "0")
            + ","
            + str(millis).rjust(3, "0")
        )

    def format(self, record):
        """The formatted record."""
        values = {
            "name": record.name,
            "levelno": record.levelno,
            "levelname": record.levelname,
            "msg": record.msg,
            "message": record.getMessage(),
            "asctime": self.formatTime(record, self.datefmt),
            "created": record.created,
        }
        try:
            text = self._fmt % values
        except (KeyError, ValueError, TypeError):
            text = str(self._fmt)
        return text


class Handler:

    def __init__(self, level=NOTSET):
        self.level = level
        self.formatter = None

    def setLevel(self, level):
        self.level = _coerce_level(level)

    def setFormatter(self, fmt):
        self.formatter = fmt

    def format(self, record):
        if self.formatter is None:
            return str(record.getMessage())
        return self.formatter.format(record)

    def emit(self, record):
        text = self.format(record)
        self.stream.write(text + chr(10))

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def handle(self, record):
        """Writes the record when it passes this handler's own level."""
        if record.levelno >= self.level:
            self.emit(record)


class StreamHandler(Handler):
    """A handler that writes each record to a stream, defaulting to stderr."""

    def __init__(self, stream=None, level=NOTSET):
        Handler.__init__(self, level)
        self.stream = stream

    def emit(self, record):
        text = self.format(record)
        if self.stream is None:
            sys.stderr.write(text + chr(10))
        else:
            self.stream.write(text + chr(10))


class FileHandler(StreamHandler):
    """A handler that writes each record to a file it opens itself."""

    def __init__(self, filename, mode="a", encoding=None, delay=False,
                 errors=None):
        self.baseFilename = str(filename)
        self.mode = mode
        self.encoding = encoding
        self.delay = delay
        self._file = None
        if not delay:
            self._file = open(self.baseFilename, mode, encoding=encoding)
        StreamHandler.__init__(self, self._file, NOTSET)

    def emit(self, record):
        if self._file is None:
            self._file = open(self.baseFilename, self.mode,
                              encoding=self.encoding)
            self.stream = self._file
        text = self.format(record)
        self._file.write(text + chr(10))
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


# The handler CPython falls back to when no other one took the record. It has no
# formatter and writes to stderr, so a program that never configured logging
# still reports warnings and errors.
lastResort = StreamHandler()
lastResort.setLevel(WARNING)
lastResort.setFormatter(Formatter("%(message)s"))


class NullHandler(Handler):
    """A handler that discards everything, as a library default."""

    def __init__(self, level=NOTSET):
        Handler.__init__(self, level)
        self.stream = None

    def handle(self, record):
        return None

    def emit(self, record):
        return None


class Logger:
    """A named channel with a level, a handler list and a parent."""

    def __init__(self, name, level=NOTSET):
        self.name = name
        self.level = level
        self.handlers = []
        self.parent = None
        self.propagate = True
        self.disabled = False

    def setLevel(self, level):
        self.level = _coerce_level(level)

    def getEffectiveLevel(self):
        """The first level set on this logger or an ancestor."""
        current = self
        while current is not None:
            if current.level != NOTSET:
                return current.level
            current = current.parent
        return WARNING

    def isEnabledFor(self, level):
        if self.disabled:
            return False
        return level >= self.getEffectiveLevel()

    def addHandler(self, handler):
        if handler not in self.handlers:
            self.handlers.append(handler)

    def removeHandler(self, handler):
        if handler in self.handlers:
            self.handlers.remove(handler)

    def _log(self, level, msg, args, exc_info):
        if not self.isEnabledFor(level):
            return
        # The caller's file and line are L3 details here, so a record carries the
        # placeholder path and a zero line number.
        pathname = "?"
        lineno = 0
        record = LogRecord(self.name, level, pathname, lineno, msg, args, exc_info)
        self.handle(record)

    def handle(self, record):
        """Offers the record to this logger's handlers, then its parent's."""
        found = False
        current = self
        while current is not None:
            for handler in current.handlers:
                found = True
                handler.handle(record)
            if not current.propagate:
                break
            current = current.parent
        # When nothing handled it, the last-resort handler reports the record on
        # stderr so a program that never configured logging still shows errors.
        if not found and record.levelno >= lastResort.level:
            lastResort.handle(record)

    def debug(self, msg, *args, **kwargs):
        self._log(DEBUG, msg, args, kwargs.get("exc_info"))

    def info(self, msg, *args, **kwargs):
        self._log(INFO, msg, args, kwargs.get("exc_info"))

    def warning(self, msg, *args, **kwargs):
        self._log(WARNING, msg, args, kwargs.get("exc_info"))

    def warn(self, msg, *args, **kwargs):
        self._log(WARNING, msg, args, kwargs.get("exc_info"))

    def error(self, msg, *args, **kwargs):
        self._log(ERROR, msg, args, kwargs.get("exc_info"))

    def critical(self, msg, *args, **kwargs):
        self._log(CRITICAL, msg, args, kwargs.get("exc_info"))

    def fatal(self, msg, *args, **kwargs):
        self._log(CRITICAL, msg, args, kwargs.get("exc_info"))

    def exception(self, msg, *args, **kwargs):
        self._log(ERROR, msg, args, True)

    def log(self, level, msg, *args, **kwargs):
        self._log(level, msg, args, kwargs.get("exc_info"))


# Every logger by name, so two `getLogger("x")` calls share one object.
_loggers = {}

_root = Logger("root", WARNING)


def getLogger(name=None):
    """The logger called `name`, creating it the first time."""
    if name is None or name == "":
        return _root
    found = _loggers.get(name)
    if found is not None:
        return found
    logger = Logger(name, NOTSET)
    # A dotted name nests under its longest existing prefix, so
    # `app.child` propagates to `app`'s handlers rather than straight to root.
    parent = _root
    if "." in name:
        prefix = name
        while "." in prefix:
            prefix = prefix[: prefix.rfind(".")]
            found = _loggers.get(prefix)
            if found is not None:
                parent = found
                break
    logger.parent = parent
    _loggers[name] = logger
    return logger


def disable(level=CRITICAL):
    """Stops loggers whose effective level is at or below `level`."""
    for logger in _loggers.values():
        if logger.getEffectiveLevel() <= level:
            logger.disabled = True


def shutdown():
    """Flushes every handler; there is nothing else to release here."""
    for handler in _root.handlers:
        handler.flush()
    for logger in _loggers.values():
        for handler in logger.handlers:
            handler.flush()


def basicConfig(
    filename=None,
    filemode="a",
    level=NOTSET,
    stream=None,
    format=None,
    datefmt=None,
    force=False,
    handlers=None,
):
    """Installs one stream handler on the root logger, unless it has one."""
    if handlers is not None:
        for handler in handlers:
            _root.addHandler(handler)
    elif force or not _root.handlers:
        if stream is None and filename is not None:
            stream = open(filename, filemode)
        if stream is None:
            stream = sys.stderr
        handler = StreamHandler(stream)
        handler.setFormatter(Formatter(format, datefmt))
        _root.handlers = [handler]
    if level != NOTSET:
        _root.setLevel(level)
    return _root.handlers


def debug(msg, *args, **kwargs):
    _root.debug(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    _root.info(msg, *args, **kwargs)


def warning(msg, *args, **kwargs):
    _root.warning(msg, *args, **kwargs)


def warn(msg, *args, **kwargs):
    _root.warning(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    _root.error(msg, *args, **kwargs)


def critical(msg, *args, **kwargs):
    _root.critical(msg, *args, **kwargs)


def fatal(msg, *args, **kwargs):
    _root.critical(msg, *args, **kwargs)


def exception(msg, *args, **kwargs):
    _root.exception(msg, *args, **kwargs)


def log(level, msg, *args, **kwargs):
    _root.log(level, msg, *args, **kwargs)
