"""Policy framework for the email package.

Allows fine grained feature control of how the package parses and emits data.
"""

import re
import abc
from email import header
from email import charset as _charset
from email.utils import _has_surrogates

__all__ = [
    "Policy",
    "Compat32",
    "compat32",
]

# validation regex from RFC 5322, equivalent to pattern re.compile("[!-9;-~]+$")
valid_header_name_re = re.compile("[\x21-\x39\x3b-\x7e]+$")


def validate_header_name(name):
    """Reject a field name that RFC 5322 does not allow."""
    if not valid_header_name_re.match(name):
        raise ValueError("Header field name contains invalid characters: " + repr(name))


def _append_doc(doc, added_doc):
    doc = doc.rsplit('\n', 1)[0]
    added_doc = added_doc.split('\n', 1)[1]
    return doc + '\n' + added_doc


def _extend_docstrings(cls):
    """Fold a class's + docstring onto its base's, in place."""
    if cls.__doc__ and cls.__doc__.startswith("+"):
        cls.__doc__ = _append_doc(cls.__bases__[0].__doc__, cls.__doc__)
    for name, attr in cls.__dict__.items():
        current = getattr(attr, "__doc__", None)
        if current and current.startswith("+"):
            for c in (c for base in cls.__bases__ for c in base.mro()):
                doc = getattr(getattr(c, name, None), "__doc__", None)
                if doc:
                    attr.__doc__ = _append_doc(doc, current)
                    break
    return cls


class _PolicyBase:
    """Policy Object basic framework.

    This class is useless unless subclassed.  A subclass should define class
    attributes with defaults for any values that are to be managed by the
    Policy object.  The constructor will then allow non-default values to be
    set for these attributes at instance creation time.  The instance will be
    callable, taking these same attributes keyword arguments, and returning a
    new instance identical to the called instance except for those values
    changed by the keyword arguments.  Instances may be added, yielding new
    instances with any non-default values from the right hand operand
    overriding those in the left hand operand.

    The repr of an instance can be used to reconstruct the object if and only
    if the repr of the values can be used to reconstruct those values.
    """

    def __init__(self, **kw):
        """Create new Policy, possibly overriding some defaults."""
        for name, value in kw.items():
            if hasattr(self, name):
                # The attribute is a class default, so the instance gets its
                # own copy.  Going through object.__setattr__ skips the
                # read-only __setattr__ below without touching __dict__,
                # which is a snapshot here rather than a live mapping.
                object.__setattr__(self, name, value)
            else:
                raise TypeError(
                    "{} is an invalid keyword argument for {}".format(
                        repr(name), self.__class__.__name__
                    )
                )

    def __repr__(self):
        args = []
        for name, value in self.__dict__.items():
            args.append("{}={}".format(name, repr(value)))
        return "{}({})".format(self.__class__.__name__, ", ".join(args))

    def clone(self, **kw):
        """Return a new instance with specified attributes changed."""
        newpolicy = object.__new__(self.__class__)
        for attr, value in self.__dict__.items():
            object.__setattr__(newpolicy, attr, value)
        for attr, value in kw.items():
            if not hasattr(self, attr):
                raise TypeError(
                    "{} is an invalid keyword argument for {}".format(
                        repr(attr), self.__class__.__name__
                    )
                )
            object.__setattr__(newpolicy, attr, value)
        return newpolicy

    def __setattr__(self, name, value):
        if hasattr(self, name):
            msg = "{} object attribute {} is read-only"
        else:
            msg = "{} object has no attribute {}"
        raise AttributeError(msg.format(repr(self.__class__.__name__), repr(name)))

    def __add__(self, other):
        """Non-default values from right operand override those from left."""
        return self.clone(**other.__dict__)

    def __call__(self, **kw):
        """Return a copy of this policy with the given attributes changed."""
        return self.clone(**kw)


class Policy(_PolicyBase):
    """Controls for how messages are interpreted and formatted.

    Most of the classes and many of the methods in the email package accept
    Policy objects as parameters.  A Policy object contains a set of values
    and functions that control how input is interpreted and how output is
    rendered.
    """

    raise_on_defect = False
    linesep = "\n"
    cte_type = "8bit"
    max_line_length = 78
    mangle_from_ = False
    message_factory = None
    verify_generated_headers = True

    def handle_defect(self, obj, defect):
        """Either raise the defect or register it on obj."""
        if self.raise_on_defect:
            raise defect
        self.register_defect(obj, defect)

    def register_defect(self, obj, defect):
        """Record defect on obj."""
        obj.defects.append(defect)

    @abc.abstractmethod
    def header_source_parse(self, sourcelines):
        """Given a list of linesep terminated strings constituting the lines of
        a single header, return the (name, value) tuple that should be stored
        in the model.  The input lines should retain their terminating linesep
        characters.  The lines passed in by the email package may contain
        surrogateescaped binary data.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def header_store_parse(self, name, value):
        """Given the header name and the value provided by the application
        program, return the (name, value) that should be stored in the model.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def header_fetch_parse(self, name, value):
        """Given the header name and the value from the model, return the value
        to be returned to the application program that is requesting that
        header.  The value passed in by the email package may contain
        surrogateescaped binary data if the lines were parsed by a BytesParser.
        The returned value should not contain any surrogateescaped data.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def fold(self, name, value):
        """Given the header name and the value from the model, return a string
        containing linesep characters that implement the folding of the header
        according to the policy controls.  The value passed in by the email
        package may contain surrogateescaped binary data if the lines were
        parsed by a BytesParser.  The returned value should not contain any
        surrogateescaped data.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def fold_binary(self, name, value):
        """Given the header name and the value from the model, return binary
        data containing linesep characters that implement the folding of the
        header according to the policy controls.  The value passed in by the
        email package may contain surrogateescaped binary data.

        """
        raise NotImplementedError

    def header_max_count(self, name):
        """Return the maximum allowed number of headers named name.

        The default implementation returns None for all header names.
        """
        return None


class Compat32(Policy):
    """The backward compatibility Policy.

    It replicates the behavior of the email package version 5.1.
    """

    mangle_from_ = True

    def _sanitize_header(self, name, value):
        # A value holding surrogate-escaped bytes becomes a Header that can
        # encode them as encoded words, which plain text cannot.
        if not isinstance(value, str):
            return value
        if _has_surrogates(value):
            return header.Header(value, charset=_charset.UNKNOWN8BIT, header_name=name)
        return value

    def header_source_parse(self, sourcelines):
        """Split the lines of one header into its name and value.

        The name is everything up to the colon.  The value is the remainder of
        the first line joined with the continuation lines, minus the leading
        whitespace and any trailing line ending.
        """
        name, value = sourcelines[0].split(":", 1)
        rest = [value]
        for line in sourcelines[1:]:
            rest.append(line)
        value = "".join(rest).lstrip(" \t\r\n")
        return (name, value.rstrip("\r\n"))

    def header_store_parse(self, name, value):
        """The name and value are returned unmodified."""
        validate_header_name(name)
        return (name, value)

    def header_fetch_parse(self, name, value):
        """Return the value, sanitised if it holds binary data."""
        return self._sanitize_header(name, value)

    def fold(self, name, value):
        """Fold a header using the Header algorithm."""
        return self._fold(name, value, sanitize=True)

    def fold_binary(self, name, value):
        """Fold a header and return it as bytes."""
        folded = self._fold(name, value, sanitize=self.cte_type == "7bit")
        return folded.encode("ascii", "surrogateescape")

    def _fold(self, name, value, sanitize):
        parts = []
        parts.append("%s: " % name)
        if isinstance(value, str):
            if _has_surrogates(value):
                if sanitize:
                    h = header.Header(
                        value, charset=_charset.UNKNOWN8BIT, header_name=name
                    )
                else:
                    # Raw 8bit data cannot be split safely, because a split
                    # could land in the middle of a multibyte character.  The
                    # least harm is to leave it whole and risk a long line.
                    parts.append(value)
                    h = None
            else:
                h = header.Header(value, header_name=name)
        else:
            # Assume it is a Header-like object.
            h = value
        if h is not None:
            # The Header class reads a maxlinelen of None as the default 78.
            maxlinelen = 0
            if self.max_line_length is not None:
                maxlinelen = self.max_line_length
            parts.append(h.encode(linesep=self.linesep, maxlinelen=maxlinelen))
        parts.append(self.linesep)
        return "".join(parts)


compat32 = Compat32()
