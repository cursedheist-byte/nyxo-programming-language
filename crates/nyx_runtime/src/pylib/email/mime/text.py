"""Class representing text/* type MIME documents."""

__all__ = ["MIMEText"]

from email.mime.nonmultipart import MIMENonMultipart


class MIMEText(MIMENonMultipart):
    """Class for generating text/* type MIME documents."""

    def __init__(self, _text, _subtype="plain", _charset=None, *, policy=None):
        """Create a text part holding '_text'.

        '_subtype' defaults to 'plain'.  '_charset' is added to the
        Content-Type, and defaults to 'us-ascii' or 'utf-8' depending on
        whether the text fits in ASCII.  Setting a charset also sets the
        Content-Transfer-Encoding header.
        """
        # The charset is chosen from the text itself when it is not given.
        if _charset is None:
            try:
                _text.encode("us-ascii")
                _charset = "us-ascii"
            except UnicodeEncodeError:
                _charset = "utf-8"

        MIMENonMultipart.__init__(self, "text", _subtype, policy=policy, charset=str(_charset))

        self.set_payload(_text, _charset)
