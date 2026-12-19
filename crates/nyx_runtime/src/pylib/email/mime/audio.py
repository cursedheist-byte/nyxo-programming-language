"""Class representing audio/* type MIME documents."""

__all__ = ["MIMEAudio"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEAudio(MIMENonMultipart):
    """Class for generating audio/* MIME documents."""

    def __init__(
        self, _audiodata, _subtype=None, _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an audio part holding the bytes in '_audiodata'.

        '_subtype' is guessed from the data (au, wav or aiff) when it is not
        given, and a 'TypeError' is raised when it cannot be guessed.
        '_encoder' performs the transport encoding and defaults to base64.
        Extra keyword arguments become parameters on the Content-Type.
        """
        if _subtype is None:
            _subtype = _what(_audiodata)
        if _subtype is None:
            raise TypeError("Could not find audio MIME subtype")
        MIMENonMultipart.__init__(self, "audio", _subtype, policy=policy, **_params)
        self.set_payload(_audiodata)
        _encoder(self)


_rules = []


def _what(data):
    """Name the audio type 'data' starts with, or 'None'."""
    for testfn in _rules:
        res = testfn(data)
        if res:
            return res
    return None


def rule(rulefunc):
    """Register a subtype detector."""
    _rules.append(rulefunc)
    return rulefunc


@rule
def _aiff(h):
    if not h.startswith(b"FORM"):
        return None
    if h[8:12] in (b"AIFC", b"AIFF"):
        return "x-aiff"
    return None


@rule
def _au(h):
    if h.startswith(b".snd"):
        return "basic"
    return None


@rule
def _wav(h):
    # 'RIFF' <len> 'WAVE' 'fmt ' <len>
    if not h.startswith(b"RIFF") or h[8:12] != b"WAVE" or h[12:16] != b"fmt ":
        return None
    return "x-wav"
