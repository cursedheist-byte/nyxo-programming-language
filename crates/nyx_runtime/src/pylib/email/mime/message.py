"""Class representing message/* MIME documents."""

__all__ = ["MIMEMessage"]

from email import message
from email.mime.nonmultipart import MIMENonMultipart


class MIMEMessage(MIMENonMultipart):
    """Class representing message/* MIME documents."""

    def __init__(self, _msg, _subtype="rfc822", *, policy=None):
        """Wrap the message object '_msg' in a message part.

        '_msg' has to be a 'Message' instance.  '_subtype' defaults to
        'rfc822', the name the MIME standard uses for an enclosed message.
        """
        MIMENonMultipart.__init__(self, "message", _subtype, policy=policy)
        if not isinstance(_msg, message.Message):
            raise TypeError("Argument is not an instance of Message")
        # The base class method is used here because the non-multipart
        # 'attach' refuses every subpart.
        message.Message.attach(self, _msg)
        self.set_default_type("message/rfc822")
