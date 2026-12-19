"""Class representing application/* type MIME documents."""

__all__ = ["MIMEApplication"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEApplication(MIMENonMultipart):
    """Class for generating application/* MIME documents."""

    def __init__(
        self, _data, _subtype="octet-stream", _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an application part holding the bytes in '_data'.

        '_subtype' defaults to 'octet-stream'.  '_encoder' performs the
        transport encoding of the data and defaults to base64.  Extra keyword
        arguments become parameters on the Content-Type.
        """
        if _subtype is None:
            raise TypeError("Invalid application MIME subtype")
        MIMENonMultipart.__init__(self, "application", _subtype, policy=policy, **_params)
        self.set_payload(_data)
        _encoder(self)
