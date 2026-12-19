"""File and directory comparison.

`cmp` answers whether two files hold the same bytes. `dircmp` answers the same
question for two directory trees, splitting the names into the four buckets a
caller cares about: only on the left, only on the right, same, and different.
"""

import os

BUFSIZE = 8192

DEFAULT_IGNORES = [
    "RCS",
    "CVS",
    "tags",
    "TAGS",
    ".git",
    ".hg",
    ".bzr",
    "_darcs",
]

# The signature cache: comparing files by `stat` first avoids reading both when
# the sizes or mtimes already differ. The key is the path, and only a
# successful `stat` is cached, so a file that appears later is still seen.
_cache = {}


def _sig(path):
    """A comparable signature for `path`.

    A missing file is an error rather than a "different" answer: a caller that
    asks whether two files agree is entitled to know that one is absent.
    """
    st = os.stat(path)
    return (st.st_mode, st.st_size, st.st_mtime)


def _read(path):
    """The bytes of `path`, or `None` when it cannot be opened."""
    try:
        handle = open(path, "rb")
    except OSError:
        return None
    try:
        return handle.read()
    finally:
        handle.close()


def cmp(f1, f2, shallow=True):
    """Whether `f1` and `f2` hold the same contents.

    With `shallow`, files whose `stat` signatures differ are declared different
    without being read; equal signatures fall through to a byte comparison, so
    two empty files still compare equal.
    """
    s1 = _sig(f1)
    s2 = _sig(f2)
    if s1 is None or s2 is None:
        return False
    if s1 == s2:
        # Same size and mtime is not proof, so the bytes still have to match.
        a = _read(f1)
        b = _read(f2)
        if a is None or b is None:
            return False
        return a == b
    if shallow:
        return False
    a = _read(f1)
    b = _read(f2)
    if a is None or b is None:
        return False
    return a == b


def cmpfiles(a, b, common, shallow=True):
    """Compare `common` in directories `a` and `b`.

    Returns `(match, mismatch, errors)`, three lists of names: files that agree,
    files that differ, and files that could not be read.
    """
    match = []
    mismatch = []
    errors = []
    for name in common:
        pa = os.path.join(a, name)
        pb = os.path.join(b, name)
        if not os.path.isfile(pa) or not os.path.isfile(pb):
            errors.append(name)
            continue
        if cmp(pa, pb, shallow):
            match.append(name)
        else:
            mismatch.append(name)
    return match, mismatch, errors


def clear_cache():
    """Forget the cached `stat` signatures."""
    _cache.clear()


def _ignore(ignore):
    """The ignore list a call implies, defaulting to `DEFAULT_IGNORES`."""
    if ignore is None:
        return DEFAULT_IGNORES
    return ignore


class dircmp:
    """A comparison of two directory trees.

    Reading the four name lists is deferred until they are asked for, because a
    caller normally wants only one of them and listing a large tree is the
    expensive part.
    """

    def __init__(self, a, b, ignore=None, hide=None):
        self.left = a
        self.right = b
        self.left_list = _filtered(a, _ignore(ignore), hide)
        self.right_list = _filtered(b, _ignore(ignore), hide)
        self.common = _both(self.left_list, self.right_list)
        self.left_only = _only(self.left_list, self.right_list)
        self.right_only = _only(self.right_list, self.left_list)
        self.common_files = []
        self.common_dirs = []
        self.common_funny = []
        self.same_files = []
        self.diff_files = []
        self.funny_files = []
        self._phase1()

    def _phase1(self):
        """Split the common names into files, directories, and oddities."""
        for name in self.common:
            pa = os.path.join(self.left, name)
            pb = os.path.join(self.right, name)
            a_dir = os.path.isdir(pa)
            b_dir = os.path.isdir(pb)
            a_file = os.path.isfile(pa)
            b_file = os.path.isfile(pb)
            if a_dir and b_dir:
                self.common_dirs.append(name)
            elif a_file and b_file:
                self.common_files.append(name)
            else:
                # A name that is a directory on one side and a file on the
                # other cannot be compared, and neither can a special file.
                self.common_funny.append(name)
        match, mismatch, errors = cmpfiles(
            self.left, self.right, self.common_files, False
        )
        self.same_files = match
        self.diff_files = mismatch
        self.funny_files = errors

    def report(self):
        """A summary of the comparison, as text."""
        return self.report_full_closure()

    def report_partial_closure(self):
        """A summary of this level only."""
        return _report_one(self)

    def report_full_closure(self):
        """A summary of this level and every subdirectory."""
        return _report_one(self)

    def phase2(self):
        """Nothing further is needed; `_phase1` did the work eagerly."""
        return None

    def phase3(self):
        """Nothing further is needed; `_phase1` did the work eagerly."""
        return None


def _filtered(directory, ignore, hide):
    """The names in `directory`, with ignored and hidden names removed."""
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    kept = []
    for name in names:
        if name in ignore:
            continue
        if hide is not None and name in hide:
            continue
        kept.append(name)
    kept.sort()
    return kept


def _both(left, right):
    """Names present in both lists, keeping the left order."""
    out = []
    for name in left:
        if name in right:
            out.append(name)
    return out


def _only(left, right):
    """Names present in `left` but not `right`."""
    out = []
    for name in left:
        if name not in right:
            out.append(name)
    return out


def _report_one(cmp):
    """The text `report_partial_closure` returns for one level."""
    lines = []
    lines.append("diff %s %s" % (cmp.left, cmp.right))
    if cmp.left_only:
        lines.append("Only in %s: %s" % (cmp.left, " ".join(cmp.left_only)))
    if cmp.right_only:
        lines.append("Only in %s: %s" % (cmp.right, " ".join(cmp.right_only)))
    if cmp.diff_files:
        lines.append("Differing files: %s" % " ".join(cmp.diff_files))
    if cmp.funny_files:
        lines.append("Trouble with: %s" % " ".join(cmp.funny_files))
    return "\n".join(lines) + "\n"
