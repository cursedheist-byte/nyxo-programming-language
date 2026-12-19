"""Base class for MIME multipart/* type messages."""

__all__ = ["MIMEMultipart"]

from email.mime.base import MIMEBase


class MIMEMultipart(MIMEBase):
    """Base class for MIME multipart/* type messages."""

    def __init__(
        self, _subtype="mixed", boundary=None, _subparts=None, *, policy=None, **_params
    ):
        """Create a multipart message, 'multipart/mixed' by default.

        '_subtype' is the subtype.  'boundary' is the boundary string, worked
        out from the parts when it is not given.  '_subparts' is an iterable of
        initial parts, and more can be added later with 'attach'.  Extra
        keyword arguments become parameters on the Content-Type.
        """
        MIMEBase.__init__(self, "multipart", _subtype, policy=policy, **_params)

        # 'is_multipart' assumes '_payload' is a list for a multipart message.
        self._payload = []

        if _subparts:
            for p in _subparts:
                self.attach(p)
        if boundary:
            self.set_boundary(boundary)
