"""Class representing image/* type MIME documents."""

__all__ = ["MIMEImage"]

from email import encoders
from email.mime.nonmultipart import MIMENonMultipart


class MIMEImage(MIMENonMultipart):
    """Class for generating image/* type MIME documents."""

    def __init__(
        self, _imagedata, _subtype=None, _encoder=encoders.encode_base64, *, policy=None, **_params
    ):
        """Create an image part holding the bytes in '_imagedata'.

        '_subtype' is guessed from the data when it is not given, and a
        'TypeError' is raised when it cannot be guessed.  '_encoder' performs
        the transport encoding and defaults to base64.  Extra keyword arguments
        become parameters on the Content-Type.
        """
        _subtype = _what(_imagedata) if _subtype is None else _subtype
        if _subtype is None:
            raise TypeError("Could not guess image MIME subtype")
        MIMENonMultipart.__init__(self, "image", _subtype, policy=policy, **_params)
        self.set_payload(_imagedata)
        _encoder(self)


_rules = []


def _what(data):
    """Name the image type 'data' starts with, or 'None'."""
    for rule in _rules:
        res = rule(data)
        if res:
            return res
    return None


def rule(rulefunc):
    """Register a subtype detector."""
    _rules.append(rulefunc)
    return rulefunc


@rule
def _jpeg(h):
    """JPEG data with JFIF or Exif markers, and raw JPEG."""
    if h[6:10] in (b"JFIF", b"Exif"):
        return "jpeg"
    elif h[:4] == b"\xff\xd8\xff\xdb":
        return "jpeg"
    return None


@rule
def _png(h):
    if h.startswith(b"\211PNG\r\n\032\n"):
        return "png"
    return None


@rule
def _gif(h):
    """GIF, both the 87 and the 89 variant."""
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


@rule
def _tiff(h):
    """TIFF, in Motorola or Intel byte order."""
    if h[:2] in (b"MM", b"II"):
        return "tiff"
    return None


@rule
def _rgb(h):
    """SGI image library."""
    if h.startswith(b"\001\332"):
        return "rgb"
    return None


@rule
def _pbm(h):
    """Portable bitmap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"14" and h[2] in b" \t\n\r":
        return "pbm"
    return None


@rule
def _pgm(h):
    """Portable greymap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"25" and h[2] in b" \t\n\r":
        return "pgm"
    return None


@rule
def _ppm(h):
    """Portable pixmap."""
    if len(h) >= 3 and h[0] == ord(b"P") and h[1] in b"36" and h[2] in b" \t\n\r":
        return "ppm"
    return None


@rule
def _rast(h):
    """Sun raster file."""
    if h.startswith(b"\x59\xA6\x6A\x95"):
        return "rast"
    return None


@rule
def _xbm(h):
    """X bitmap, X10 or X11."""
    if h.startswith(b"#define "):
        return "xbm"
    return None


@rule
def _bmp(h):
    if h.startswith(b"BM"):
        return "bmp"
    return None


@rule
def _webp(h):
    if h.startswith(b"RIFF") and h[8:12] == b"WEBP":
        return "webp"
    return None


@rule
def _exr(h):
    if h.startswith(b"\x76\x2f\x31\001"):
        return "exr"
    return None
