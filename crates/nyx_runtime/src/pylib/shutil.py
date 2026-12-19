"""`shutil`, file and directory copying over the `os` primitives.

Each helper is written over `os`, so a copy is a read followed by a write rather
than a kernel-level clone. That keeps the behaviour identical across platforms
at the cost of a buffer, which is the trade the rest of this runtime makes.
"""

import os

COPY_BUFSIZE = 1 << 16


def copyfileobj(fsrc, fdst, length=0):
    """Copy one open file object into another until the source ends."""
    if not length:
        length = COPY_BUFSIZE
    while True:
        buf = fsrc.read(length)
        if not buf:
            break
        fdst.write(buf)


def copyfile(src, dst, follow_symlinks=True):
    """Copy the contents of `src` onto `dst`, returning `dst`."""
    with open(src, "rb") as fsrc:
        with open(dst, "wb") as fdst:
            copyfileobj(fsrc, fdst)
    return dst


def copymode(src, dst, follow_symlinks=True):
    """Copy the permission bits, which this runtime does not model."""
    return None


def copystat(src, dst, follow_symlinks=True):
    """Copy the metadata, which this runtime does not model."""
    return None


def copy(src, dst, follow_symlinks=True):
    """Copy `src` to `dst`, treating the destination as a file."""
    return copyfile(src, dst)


def copy2(src, dst, follow_symlinks=True):
    """`copy`, followed by the metadata, which is a no-op here."""
    copyfile(src, dst)
    copystat(src, dst)
    return dst


def copytree(src, dst, ignore=None, dirs_exist_ok=False):
    """Copy a whole directory tree, returning the destination."""
    if os.path.exists(dst) and not dirs_exist_ok:
        raise OSError("destination already exists: " + str(dst))
    if not os.path.exists(dst):
        os.makedirs(dst)
    names = os.listdir(src)
    if ignore is not None:
        names = [n for n in names if n not in ignore(src, names)]
    for name in names:
        s = os.path.join(src, name)
        d = os.path.join(dst, name)
        if os.path.isdir(s):
            copytree(s, d, ignore, dirs_exist_ok)
        else:
            copy2(s, d)
    return dst


def move(src, dst):
    """Move `src` to `dst`, copying when a rename is not possible."""
    try:
        os.rename(src, dst)
        return dst
    except OSError:
        pass
    if os.path.isdir(src):
        copytree(src, dst, dirs_exist_ok=True)
        rmtree(src)
    else:
        copy2(src, dst)
        os.remove(src)
    return dst


def rmtree(path, ignore_errors=False):
    """Remove a directory and everything under it."""
    try:
        for name in os.listdir(path):
            child = os.path.join(path, name)
            if os.path.isdir(child):
                if not _is_link(child):
                    rmtree(child, ignore_errors)
                    continue
            os.remove(child)
        os.rmdir(path)
    except OSError:
        if not ignore_errors:
            raise


def _is_link(path):
    """Whether `path` is a symbolic link, which a removal must not follow."""
    try:
        return os.path.islink(path)
    except AttributeError:
        return False


def disk_usage(path):
    """Free and total bytes, which this runtime does not measure."""
    raise NotImplementedError("shutil.disk_usage is not available")


def which(cmd, mode=os.F_OK | os.X_OK, path=None):
    """The full path of an executable, or `None` when it is not on the path."""
    if path is None:
        path = os.environ.get("PATH", "")
    exts = [""]
    if os.name == "nt":
        # Windows resolves an extensionless command through `PATHEXT`.
        exts = [".exe", ".bat", ".cmd", ".com", ""]
        if "." in cmd or "/" in cmd or os.sep in cmd:
            exts = [""]
    for directory in path.split(os.pathsep):
        if not directory:
            continue
        for ext in exts:
            candidate = os.path.join(directory, cmd + ext)
            if os.path.isfile(candidate):
                return candidate
    return None


def get_terminal_size(fallback=(80, 24)):
    """The terminal size, which this runtime does not measure."""
    return fallback
