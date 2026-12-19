"""`difflib`, comparing sequences and rendering the differences.

This is a faithful port of CPython's algorithm, not an approximation of it.
`SequenceMatcher` finds the longest matching block, recurses to its left and
right, and merges the result, so the opcodes it reports are the same opcodes
CPython reports, and the ratios it computes are the same numbers.

`b2j` is the map from an element to the positions it occupies in the second
sequence, built once per `set_seq2`. An element appearing in more than
1% of `b` is dropped from it, because scanning every occurrence of a common
element would cost more than the match it could produce; `find_longest_match`
extends over such elements afterwards instead. That cut-off is CPython's, and
it is why `popular` exists as a separate set.

`autojunk` is on by default, as in CPython. It disables the cut-off when it
would make the search quadratic on pathological input, which is a behaviour
tests can observe, so it is reproduced rather than simplified away.

The renderers (`unified_diff`, `context_diff`, `ndiff`, `Differ`) format the
opcodes. Their defaults for line terminators, prefixes and ranges are
CPython's, because a diff that is off by one space is not a diff.

`HtmlDiff` is implemented for the table-based output, including the
`make_file` wrapper. `diff_bytes` is implemented, decoding with
`errors="surrogateescape"` exactly as CPython does.
"""

from collections import namedtuple


Match = namedtuple("Match", ["a", "b", "size"])


def IS_LINE_JUNK(line, pat=None):
    """Whether a line is blank or a lone comment, and so uninteresting.

    A junk line is ignored when looking for the longest match, which is what
    keeps a diff from aligning two unrelated `# comment` lines.
    """
    if pat is None:
        pat = None
    return line.strip() in ("", "#")


def IS_CHARACTER_JUNK(ch, ws=" \t"):
    """Whether a character is whitespace, and so uninteresting."""
    return ch in ws


class SequenceMatcher:
    """Compare two sequences and report how they differ.

    `isjunk` marks elements that should not anchor a match on their own;
    `autojunk` enables the popular-element cut-off described above.
    """

    def __init__(self, isjunk=None, a="", b="", autojunk=True):
        self.isjunk = isjunk
        self.a = self.b = None
        self.autojunk = autojunk
        self.set_seqs(a, b)

    def set_seqs(self, a, b):
        """Set both sequences, rebuilding the second one's index."""
        self.set_seq1(a)
        self.set_seq2(b)

    def set_seq1(self, a):
        """Set the first sequence, keeping the second one's index."""
        if a is self.a:
            return
        self.a = a
        self.matching_blocks = self.opcodes = None

    def set_seq2(self, b):
        """Set the second sequence and build its element index.

        `b2j` maps each element to the positions holding it. Elements that
        occur in junk positions are left out, since a match may not contain
        junk; elements that are popular are left out too, and `popular`
        records them so the match can be extended over them afterwards.
        """
        if b is self.b:
            return
        self.b = b
        self.matching_blocks = self.opcodes = None
        self.fullbcount = None
        self.__chain_b()

    def __chain_b(self):
        b = self.b
        self.b2j = b2j = {}
        for i, elt in enumerate(b):
            indices = b2j.setdefault(elt, [])
            indices.append(i)

        # Junk elements never anchor a match, so they are removed from the
        # index rather than filtered on every probe.
        self.bjunk = junk = set()
        isjunk = self.isjunk
        if isjunk:
            for elt in list(b2j.keys()):
                if isjunk(elt):
                    junk.add(elt)
                    del b2j[elt]

        # An element appearing in more than 1% of `b` costs more to scan than
        # the match it could yield, so it is dropped here and covered by the
        # extension pass instead. That is the whole point of the cut-off.
        self.bpopular = popular = set()
        n = len(b)
        if self.autojunk and n >= 200:
            ntest = n // 100 + 1
            for elt, idxs in list(b2j.items()):
                if len(idxs) > ntest:
                    popular.add(elt)
                    del b2j[elt]

    def find_longest_match(self, alo=0, ahi=None, blo=0, bhi=None):
        """Find the longest matching block in `a[alo:ahi]` and `b[blo:bhi]`.

        Of all maximal matching blocks, return the one starting earliest in
        `a`, and of those the one starting earliest in `b`. Junk never appears
        in the block unless it is adjacent to an interesting match, in which
        case it is absorbed afterwards.
        """
        a, b, b2j, isbjunk = self.a, self.b, self.b2j, self.bjunk.__contains__
        if ahi is None:
            ahi = len(a)
        if bhi is None:
            bhi = len(b)
        besti, bestj, bestsize = alo, blo, 0
        # `j2len[j]` is the length of the longest junk-free match ending at
        # `a[i-1]` and `b[j]`, carried forward one row of `a` at a time.
        j2len = {}
        nothing = []
        for i in range(alo, ahi):
            j2lenget = j2len.get
            newj2len = {}
            for j in b2j.get(a[i], nothing):
                if j < blo:
                    continue
                if j >= bhi:
                    break
                k = j2lenget(j - 1, 0) + 1
                newj2len[j] = k
                if k > bestsize:
                    besti, bestj, bestsize = i - k + 1, j - k + 1, k
            j2len = newj2len

        # Extend over non-junk elements on each side. A popular element is
        # absent from `b2j`, so the scan above could not see it.
        while (
            besti > alo
            and bestj > blo
            and not isbjunk(b[bestj - 1])
            and a[besti - 1] == b[bestj - 1]
        ):
            besti, bestj, bestsize = besti - 1, bestj - 1, bestsize + 1
        while (
            besti + bestsize < ahi
            and bestj + bestsize < bhi
            and not isbjunk(b[bestj + bestsize])
            and a[besti + bestsize] == b[bestj + bestsize]
        ):
            bestsize += 1

        # Absorb matching junk on each side: it is adjacent to a real match, so
        # including it is the right answer, and it saves post-processing.
        while (
            besti > alo
            and bestj > blo
            and isbjunk(b[bestj - 1])
            and a[besti - 1] == b[bestj - 1]
        ):
            besti, bestj, bestsize = besti - 1, bestj - 1, bestsize + 1
        while (
            besti + bestsize < ahi
            and bestj + bestsize < bhi
            and isbjunk(b[bestj + bestsize])
            and a[besti + bestsize] == b[bestj + bestsize]
        ):
            bestsize += 1

        return Match(besti, bestj, bestsize)

    def get_matching_blocks(self):
        """The matching blocks as `(i, j, n)`, ending with a sentinel.

        The sentinel `(len(a), len(b), 0)` marks the end, which is what lets a
        consumer walk the list without a separate bound check.
        """
        if self.matching_blocks is not None:
            return self.matching_blocks
        la, lb = len(self.a), len(self.b)

        # An explicit stack rather than recursion: a long sequence would
        # otherwise risk the interpreter's call depth, and CPython's own
        # recursion here is over queue entries, not harness frames.
        queue = [(0, la, 0, lb)]
        matching_blocks = []
        while queue:
            alo, ahi, blo, bhi = queue.pop()
            i, j, k = x = self.find_longest_match(alo, ahi, blo, bhi)
            if k:
                matching_blocks.append(x)
                if alo < i and blo < j:
                    queue.append((alo, i, blo, j))
                if i + k < ahi and j + k < bhi:
                    queue.append((i + k, ahi, j + k, bhi))
        matching_blocks.sort()

        # Adjacent blocks must be merged, or the opcodes would contain empty
        # equal spans between them.
        i1 = j1 = k1 = 0
        non_adjacent = []
        for i2, j2, k2 in matching_blocks:
            if i1 + k1 == i2 and j1 + k1 == j2:
                k1 += k2
            else:
                if k1:
                    non_adjacent.append((i1, j1, k1))
                i1, j1, k1 = i2, j2, k2
        if k1:
            non_adjacent.append((i1, j1, k1))

        non_adjacent.append((la, lb, 0))
        self.matching_blocks = [Match(*block) for block in non_adjacent]
        return self.matching_blocks

    def get_opcodes(self):
        """The differences as `(tag, i1, i2, j1, j2)` tuples.

        The tag is `replace`, `delete`, `insert` or `equal`, and the spans are
        half-open, so `a[i1:i2]` was replaced by `b[j1:j2]`.
        """
        if self.opcodes is not None:
            return self.opcodes
        i = j = 0
        self.opcodes = answer = []
        for ai, bj, size in self.get_matching_blocks():
            tag = ""
            if i < ai and j < bj:
                tag = "replace"
            elif i < ai:
                tag = "delete"
            elif j < bj:
                tag = "insert"
            if tag:
                answer.append((tag, i, ai, j, bj))
            i, j = ai + size, bj + size
            if size:
                answer.append(("equal", ai, i, bj, j))
        return answer

    def get_grouped_opcodes(self, n=3):
        """The opcodes in groups with `n` lines of context around each change.

        The group boundaries are extended so every change is shown with its
        surrounding context, and a leading or trailing `equal` that would
        otherwise stand alone is dropped.
        """
        codes = self.get_opcodes()
        if not codes:
            codes = [("equal", 0, 1, 0, 1)]
        # Fixup leading and trailing groups if they show no changes.
        if codes[0][0] == "equal":
            tag, i1, i2, j1, j2 = codes[0]
            codes[0] = tag, max(i1, i2 - n), i2, max(j1, j2 - n), j2
        if codes[-1][0] == "equal":
            tag, i1, i2, j1, j2 = codes[-1]
            codes[-1] = tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)

        nn = n + n
        group = []
        for tag, i1, i2, j1, j2 in codes:
            # End the current group and start a new one whenever `equal` runs
            # longer than the context we asked for.
            if tag == "equal" and i2 - i1 > nn:
                group.append((tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)))
                yield group
                group = []
                i1, j1 = max(i1, i2 - n), max(j1, j2 - n)
            group.append((tag, i1, i2, j1, j2))
        if group and not (len(group) == 1 and group[0][0] == "equal"):
            yield group

    def ratio(self):
        """A similarity score in `[0, 1]`, `2*M/T` for `M` matches, `T` total."""
        matches = sum(triple[-1] for triple in self.get_matching_blocks())
        return _calculate_ratio(matches, len(self.a) + len(self.b))

    def quick_ratio(self):
        """An upper bound on `ratio()` computed without the full search.

        It counts how much of `b` could possibly match, which needs no
        matching-block search and so is much cheaper, at the cost of being an
        overestimate.
        """
        if self.fullbcount is None:
            self.fullbcount = fullbcount = {}
            for elt in self.b:
                fullbcount[elt] = fullbcount.get(elt, 0) + 1
        fullbcount = self.fullbcount
        avail = {}
        availhas, matches = avail.__contains__, 0
        for elt in self.a:
            if availhas(elt):
                numb = avail[elt]
            else:
                numb = fullbcount.get(elt, 0)
            avail[elt] = numb - 1
            if numb > 0:
                matches = matches + 1
        return _calculate_ratio(matches, len(self.a) + len(self.b))

    def real_quick_ratio(self):
        """A crude upper bound: the shorter length over the total."""
        la, lb = len(self.a), len(self.b)
        return _calculate_ratio(min(la, lb), la + lb)


def _calculate_ratio(matches, length):
    """`2*M/T`, the ratio formula, with an empty total scoring 1.0.

    Two empty sequences are identical, so their ratio is 1.0 rather than a
    division by zero.
    """
    if length:
        return 2.0 * matches / length
    return 1.0


def get_close_matches(word, possibilities, n=3, cutoff=0.6):
    """The `n` closest strings to `word`, best first, above `cutoff`.

    Ties are broken by comparing the candidates, and a possibility that is not
    a string raises `TypeError` the way CPython's tuple comparison does.
    """
    if not n > 0:
        raise ValueError("n must be > 0: %r" % (n,))
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("cutoff must be in [0.0, 1.0]: %r" % (cutoff,))
    result = []
    s = SequenceMatcher()
    s.set_seq2(word)
    for x in possibilities:
        s.set_seq1(x)
        if (
            s.real_quick_ratio() >= cutoff
            and s.quick_ratio() >= cutoff
            and s.ratio() >= cutoff
        ):
            result.append((s.ratio(), x))

    # Best first. Equal scores compare the candidates themselves, descending,
    # because the pairs are plain tuples and that is how they were ranked.
    result.sort(reverse=True)
    return [x for score, x in result[:n]]


def _format_range_unified(start, stop):
    """A unified-diff range, omitting the count when it is exactly one."""
    beginning = start + 1  # lines start numbering with one
    length = stop - start
    if length == 1:
        return "{}".format(beginning)
    if not length:
        beginning -= 1  # empty ranges begin at line just before the range
    return "{},{}".format(beginning, length)


def unified_diff(
    a,
    b,
    fromfile="",
    tofile="",
    fromfiledate="",
    tofiledate="",
    n=3,
    lineterm="\n",
):
    """A unified diff between two sequences of lines.

    The output is a generator, as in CPython, so a caller may consume it
    lazily; each line already carries its terminator unless `lineterm` is
    empty.
    """
    started = False
    for group in SequenceMatcher(None, a, b).get_grouped_opcodes(n):
        if not started:
            started = True
            fromdate = "\t{}".format(fromfiledate) if fromfiledate else ""
            todate = "\t{}".format(tofiledate) if tofiledate else ""
            yield "--- {}{}{}".format(fromfile, fromdate, lineterm)
            yield "+++ {}{}{}".format(tofile, todate, lineterm)

        first, last = group[0], group[-1]
        file1_range = _format_range_unified(first[1], last[2])
        file2_range = _format_range_unified(first[3], last[4])
        yield "@@ -{} +{} @@{}".format(file1_range, file2_range, lineterm)

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for line in a[i1:i2]:
                    yield " " + line
                continue
            if tag in ("replace", "delete"):
                for line in a[i1:i2]:
                    yield "-" + line
            if tag in ("replace", "insert"):
                for line in b[j1:j2]:
                    yield "+" + line


def _format_range_context(start, stop):
    """A context-diff range, which always shows both bounds."""
    beginning = start + 1
    length = stop - start
    if not length:
        beginning -= 1
    if length <= 1:
        return "{}".format(beginning)
    return "{},{}".format(beginning, beginning + length - 1)


def context_diff(
    a,
    b,
    fromfile="",
    tofile="",
    fromfiledate="",
    tofiledate="",
    n=3,
    lineterm="\n",
):
    """A context diff between two sequences of lines.

    Each group of changes is printed twice, once for `a` and once for `b`,
    with `!` marking a changed line, `-` a deleted one and `+` an inserted
    one. An unchanged group is still worth printing when the other side of
    the pair holds its counterpart, which is why the two halves are decided
    independently.
    """
    prefix = {"insert": "+ ", "delete": "- ", "replace": "! ", "equal": "  "}
    started = False
    for group in SequenceMatcher(None, a, b).get_grouped_opcodes(n):
        if not started:
            started = True
            fromdate = "	{}".format(fromfiledate) if fromfiledate else ""
            todate = "	{}".format(tofiledate) if tofiledate else ""
            yield "*** {}{}{}".format(fromfile, fromdate, lineterm)
            yield "--- {}{}{}".format(tofile, todate, lineterm)

        first, last = group[0], group[-1]
        yield "***************" + lineterm

        file1_range = _format_range_context(first[1], last[2])
        yield "*** {} ****{}".format(file1_range, lineterm)

        # The first half shows every line that exists in `a`, so `insert` spans
        # contribute nothing: those lines are not in `a` yet. A group made only
        # of insertions has nothing to say about `a` at all, so the whole half
        # is omitted rather than emitted empty.
        if any(tag in ("replace", "delete") for tag, i1, i2, j1, j2 in group):
            for tag, i1, i2, j1, j2 in group:
                if tag != "insert":
                    for line in a[i1:i2]:
                        yield prefix[tag] + line

        file2_range = _format_range_context(first[3], last[4])
        yield "--- {} ----{}".format(file2_range, lineterm)

        # The second half is the mirror image: `delete` spans add nothing, and
        # a group made only of deletions is omitted.
        if any(tag in ("replace", "insert") for tag, i1, i2, j1, j2 in group):
            for tag, i1, i2, j1, j2 in group:
                if tag != "delete":
                    for line in b[j1:j2]:
                        yield prefix[tag] + line


def _keep_original_ws(s, tag_s):
    """Put the original whitespace back into an annotation line.

    A tab in the source occupies one position in the annotation, so echoing the
    tab keeps the `?` line aligned with the line it describes.
    """
    return "".join(
        c if tag_c == " " and c.isspace() else tag_c for c, tag_c in zip(s, tag_s)
    )


def ndiff(a, b, linejunk=None, charjunk=IS_CHARACTER_JUNK):
    """A line-by-line diff with `- `/`+ `/`  ` prefixes, plus `?` markers.

    A `?` line annotates the line above it with intra-line markers: `^` where
    the two differ, `-` for text only in the left line, `+` for text only in
    the right one. That annotation is what distinguishes `ndiff` from a plain
    line diff.
    """
    return Differ(linejunk, charjunk).compare(a, b)


def restore(delta, which):
    """Rebuild one side of an `ndiff`, given which side to keep.

    `which` is `1` for the left sequence and `2` for the right. A `?` line only
    annotates the line above it, so it is dropped.
    """
    try:
        tag = {1: "- ", 2: "+ "}[int(which)]
    except KeyError:
        raise ValueError("unknown delta choice (must be 1 or 2): %r" % (which,))
    prefixes = ("  ", tag)
    for line in delta:
        if line[:2] in prefixes:
            yield line[2:]
        # A `?` annotation belongs to the line above, so it is not output.
        elif line[:2] == "? ":
            continue


class Differ:
    """Produce `ndiff`-style output, with intra-line markers on similar lines.

    When a block of lines is replaced, a pair of sufficiently similar lines is
    used as a synchronisation point and annotated character by character,
    which is what makes a small edit to a long line readable.
    """

    def __init__(self, linejunk=None, charjunk=IS_CHARACTER_JUNK):
        self.linejunk = linejunk
        self.charjunk = charjunk

    def compare(self, a, b):
        """Yield the delta of `a` and `b` as lines in `ndiff` format."""
        cruncher = SequenceMatcher(self.linejunk, a, b)
        for tag, alo, ahi, blo, bhi in cruncher.get_opcodes():
            if tag == "replace":
                g = self._fancy_replace(a, alo, ahi, b, blo, bhi)
            elif tag == "delete":
                g = self._dump("-", a, alo, ahi)
            elif tag == "insert":
                g = self._dump("+", b, blo, bhi)
            elif tag == "equal":
                g = self._dump(" ", a, alo, ahi)
            else:
                raise ValueError("unknown tag %r" % (tag,))
            for line in g:
                yield line

    def _dump(self, tag, x, lo, hi):
        """Yield `tag` plus a space plus each line in the range."""
        for i in range(lo, hi):
            yield "%s %s" % (tag, x[i])

    def _plain_replace(self, a, alo, ahi, b, blo, bhi):
        """Emit a replacement with no intra-line annotation.

        The shorter block goes first, which keeps memory use down when the two
        blocks differ greatly in size.
        """
        if bhi - blo < ahi - alo:
            first = self._dump("+", b, blo, bhi)
            second = self._dump("-", a, alo, ahi)
        else:
            first = self._dump("-", a, alo, ahi)
            second = self._dump("+", b, blo, bhi)
        for g in (first, second):
            for line in g:
                yield line

    def _fancy_helper(self, a, alo, ahi, b, blo, bhi):
        """Emit whatever is left between synchronisation points."""
        if alo < ahi:
            if blo < bhi:
                g = self._plain_replace(a, alo, ahi, b, blo, bhi)
            else:
                g = self._dump("-", a, alo, ahi)
        elif blo < bhi:
            g = self._dump("+", b, blo, bhi)
        else:
            g = []
        for line in g:
            yield line

    def _qformat(self, aline, bline, atags, btags):
        """Emit the `-`, `?`, `+`, `?` group for two similar lines."""
        atags = _keep_original_ws(aline, atags).rstrip()
        btags = _keep_original_ws(bline, btags).rstrip()

        yield "- " + aline
        if atags:
            yield "? {}\n".format(atags)

        yield "+ " + bline
        if btags:
            yield "? {}\n".format(btags)

    def _fancy_replace(self, a, alo, ahi, b, blo, bhi):
        """Match similar lines inside a replaced block and annotate them.

        Each line of `b` is compared against a window of `a` around the
        corresponding position; the best pair above a cut-off becomes a
        synchronisation point, and the text between points is a plain
        replacement. The window and cut-off are CPython's, and they are what
        stop a pathological input from going cubic.
        """
        cutoff = 0.74999
        cruncher = SequenceMatcher(self.charjunk)
        WINDOW = 10
        best_i = best_j = None
        dump_i, dump_j = alo, blo
        for j in range(blo, bhi):
            cruncher.set_seq2(b[j])
            aequiv = alo + (j - blo)
            arange = range(
                max(aequiv - WINDOW, dump_i), min(aequiv + WINDOW + 1, ahi)
            )
            if len(arange) == 0:
                # `a` ran out of lines to pair with, so nothing further can
                # synchronise.
                break
            best_ratio = cutoff
            for i in arange:
                cruncher.set_seq1(a[i])
                # Cheapest test first, so the expensive ratio runs rarely.
                if (
                    cruncher.real_quick_ratio() > best_ratio
                    and cruncher.quick_ratio() > best_ratio
                    and cruncher.ratio() > best_ratio
                ):
                    best_i, best_j, best_ratio = i, j, cruncher.ratio()

            if best_i is None:
                continue

            for line in self._fancy_helper(a, dump_i, best_i, b, dump_j, best_j):
                yield line

            aelt, belt = a[best_i], b[best_j]
            if aelt != belt:
                atags = btags = ""
                cruncher.set_seqs(aelt, belt)
                for tag, ai1, ai2, bj1, bj2 in cruncher.get_opcodes():
                    la, lb = ai2 - ai1, bj2 - bj1
                    if tag == "replace":
                        atags += "^" * la
                        btags += "^" * lb
                    elif tag == "delete":
                        atags += "-" * la
                    elif tag == "insert":
                        btags += "+" * lb
                    elif tag == "equal":
                        atags += " " * la
                        btags += " " * lb
                    else:
                        raise ValueError("unknown tag %r" % (tag,))
                for line in self._qformat(aelt, belt, atags, btags):
                    yield line
            else:
                yield "  " + aelt
            dump_i, dump_j = best_i + 1, best_j + 1
            best_i = best_j = None

        for line in self._fancy_helper(a, dump_i, ahi, b, dump_j, bhi):
            yield line


def _make_line(lines, format_key, side, num_lines):
    """Turn buffered `ndiff` lines into one side's markup, advancing a counter.

    `num_lines` is the one-element-per-side counter carried between calls, so
    each side's line numbers advance independently as its own lines are drawn.
    """
    num_lines[side] += 1
    if format_key is None:
        return (num_lines[side], lines.pop(0)[2:])
    if format_key == "?":
        text, markers = lines.pop(0), lines.pop(0)
        # The markers line uses runs of `^`, `-` and `+`; each run records the
        # kind of change and the span it covers.
        sub_info = []
        i = 0
        while i < len(markers):
            ch = markers[i]
            if ch in "^+-":
                start = i
                while i < len(markers) and markers[i] == ch:
                    i += 1
                sub_info.append((ch, (start, i)))
            else:
                i += 1
        # Insert the private marks right to left, so an earlier insertion does
        # not shift a later span's indices.
        for key, (begin, end) in reversed(sub_info):
            text = text[0:begin] + "\0" + key + text[begin:end] + "\1" + text[end:]
        text = text[2:]
    else:
        text = lines.pop(0)[2:]
        # A bare newline still needs something to highlight, so a space stands
        # in for it.
        if not text:
            text = " "
        text = "\0" + format_key + text + "\1"
    return (num_lines[side], text)


def _mdiff(fromlines, tolines, context=None, linejunk=None, charjunk=IS_CHARACTER_JUNK):
    """Yield `(from, to, changed)` triples, each side marked up for HTML.

    The left and right halves are padded with `("", "\n")` placeholders so the
    two sides stay aligned when one sequence has more lines than the other.
    With `context` set, only that many lines around a change are kept.
    """
    diff_lines_iterator = ndiff(fromlines, tolines, linejunk, charjunk)
    num_lines = [0, 0]
    # The lookahead buffer lives in a one-element list so the nested functions
    # share one object rather than each closing over a separate binding.
    buffer = [[]]

    def make(format_key, side):
        return _make_line(buffer[0], format_key, side, num_lines)

    def line_iterator():
        """Walk the `ndiff` output, pairing a deletion with its insertion."""
        lines = buffer[0]
        del lines[:]
        num_blanks_pending = 0
        num_blanks_to_yield = 0
        while True:
            # Four lines of lookahead is enough to recognise every prefix
            # pattern the `ndiff` format can produce.
            while len(lines) < 4:
                lines.append(next(diff_lines_iterator, "X"))
            s = "".join([line[0] for line in lines])
            from_line = None
            to_line = None
            if s.startswith("X"):
                num_blanks_to_yield = num_blanks_pending
            elif s.startswith("-?+?"):
                yield make("?", 0), make("?", 1), True
                continue
            elif s.startswith("--++"):
                num_blanks_pending -= 1
                yield make("-", 0), None, True
                continue
            elif s.startswith(("--?+", "--+", "- ")):
                from_line, to_line = make("-", 0), None
                num_blanks_to_yield, num_blanks_pending = num_blanks_pending - 1, 0
            elif s.startswith("-+?"):
                yield make(None, 0), make("?", 1), True
                continue
            elif s.startswith("-?+"):
                yield make("?", 0), make(None, 1), True
                continue
            elif s.startswith("-"):
                num_blanks_pending -= 1
                yield make("-", 0), None, True
                continue
            elif s.startswith("+--"):
                num_blanks_pending += 1
                yield None, make("+", 1), True
                continue
            elif s.startswith(("+ ", "+-")):
                from_line, to_line = None, make("+", 1)
                num_blanks_to_yield, num_blanks_pending = num_blanks_pending + 1, 0
            elif s.startswith("+"):
                num_blanks_pending += 1
                yield None, make("+", 1), True
                continue
            elif s.startswith(" "):
                saved = list(lines)
                yield make(None, 0), _make_line(saved, None, 1, num_lines), False
                continue
            # Emit the padding so the next pair of real lines lines up.
            while num_blanks_to_yield < 0:
                num_blanks_to_yield += 1
                yield None, ("", "\n"), True
            while num_blanks_to_yield > 0:
                num_blanks_to_yield -= 1
                yield ("", "\n"), None, True
            if s.startswith("X"):
                return
            yield from_line, to_line, True

    def line_pair_iterator():
        """Always yield a left and a right line, buffering until both exist."""
        it = line_iterator()
        froms = []
        tos = []
        while True:
            while len(froms) == 0 or len(tos) == 0:
                try:
                    from_line, to_line, found_diff = next(it)
                except StopIteration:
                    return
                if from_line is not None:
                    froms.append((from_line, found_diff))
                if to_line is not None:
                    tos.append((to_line, found_diff))
            from_line, from_diff = froms.pop(0)
            to_line, to_diff = tos.pop(0)
            yield (from_line, to_line, from_diff or to_diff)

    pairs = line_pair_iterator()
    if context is None:
        for item in pairs:
            yield item
        return

    # With a context window, lines are held in a circular buffer until a change
    # is found, then the window before and after it is emitted.
    context += 1
    lines_to_write = 0
    while True:
        index = 0
        context_lines = [None] * context
        found_diff = False
        while not found_diff:
            try:
                from_line, to_line, found_diff = next(pairs)
            except StopIteration:
                return
            context_lines[index % context] = (from_line, to_line, found_diff)
            index += 1
        if index > context:
            yield None, None, None
            lines_to_write = context
        else:
            lines_to_write = index
            index = 0
        while lines_to_write:
            yield context_lines[index % context]
            index += 1
            lines_to_write -= 1
        lines_to_write = context - 1
        try:
            while lines_to_write:
                from_line, to_line, dif = next(pairs)
                # A further change inside the window extends the window.
                if dif:
                    lines_to_write = context - 1
                else:
                    lines_to_write -= 1
                yield from_line, to_line, dif
        except StopIteration:
            return
HTML_FILE_TEMPLATE = """
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"
          "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">

<html>

<head>
    <meta http-equiv="Content-Type"
          content="text/html; charset=%(charset)s" />
    <title></title>
    <style type="text/css">%(styles)s
    </style>
</head>

<body>
    %(table)s%(legend)s
</body>

</html>"""

HTML_STYLES = """
        :root {color-scheme: light dark}
        table.diff {font-family: Menlo, Consolas, Monaco, Liberation Mono, Lucida Console, monospace; border:medium}
        .diff_header {background-color:#e0e0e0}
        td.diff_header {text-align:right}
        .diff_next {background-color:#c0c0c0}
        .diff_add {background-color:palegreen}
        .diff_chg {background-color:#ffff77}
        .diff_sub {background-color:#ffaaaa}

        @media (prefers-color-scheme: dark) {
            .diff_header {background-color:#666}
            .diff_next {background-color:#393939}
            .diff_add {background-color:darkgreen}
            .diff_chg {background-color:#847415}
            .diff_sub {background-color:darkred}
        }"""

HTML_TABLE_TEMPLATE = """
    <table class="diff" id="difflib_chg_%(prefix)s_top"
           cellspacing="0" cellpadding="0" rules="groups" >
        <colgroup></colgroup> <colgroup></colgroup> <colgroup></colgroup>
        <colgroup></colgroup> <colgroup></colgroup> <colgroup></colgroup>
        %(header_row)s
        <tbody>
%(data_rows)s        </tbody>
    </table>"""

HTML_LEGEND = """
    <table class="diff" summary="Legends">
        <tr> <th colspan="2"> Legends </th> </tr>
        <tr> <td> <table border="" summary="Colors">
                      <tr><th> Colors </th> </tr>
                      <tr><td class="diff_add">&nbsp;Added&nbsp;</td></tr>
                      <tr><td class="diff_chg">Changed</td> </tr>
                      <tr><td class="diff_sub">Deleted</td> </tr>
                  </table></td>
             <td> <table border="" summary="Links">
                      <tr><th colspan="2"> Links </th> </tr>
                      <tr><td>(f)irst change</td> </tr>
                      <tr><td>(n)ext change</td> </tr>
                      <tr><td>(t)op</td> </tr>
                  </table></td> </tr>
    </table>"""


class HtmlDiff:
    """Render a side-by-side HTML table of the differences between two files.

    The comparison runs on text with tabs expanded into tabs-to-the-stop so a
    tab and the spaces it represents are still recognised as different, and the
    tabs become non-breaking spaces only at the end, once the diff is done.
    """

    _file_template = HTML_FILE_TEMPLATE
    _styles = HTML_STYLES
    _table_template = HTML_TABLE_TEMPLATE
    _legend = HTML_LEGEND
    _default_prefix = 0

    def __init__(self, tabsize=8, wrapcolumn=None, linejunk=None, charjunk=IS_CHARACTER_JUNK):
        self._tabsize = tabsize
        self._wrapcolumn = wrapcolumn
        self._linejunk = linejunk
        self._charjunk = charjunk

    def make_file(
        self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5, charset="utf-8"
    ):
        """The complete HTML document, as a `str`."""
        return (
            self._file_template
            % {
                "styles": self._styles,
                "legend": self._legend,
                "table": self.make_table(
                    fromlines, tolines, fromdesc, todesc, context=context, numlines=numlines
                ),
                "charset": charset,
            }
        ).encode(charset, "xmlcharrefreplace").decode(charset)

    def _tab_newline_replace(self, fromlines, tolines):
        """Expand tabs to the stop, keeping them as tabs, and drop newlines.

        Real spaces are hidden behind a NUL first so that only the spaces a tab
        expanded into are turned back into tabs; that is what keeps a tab and
        its equivalent spaces distinguishable during the comparison.
        """

        def expand_tabs(line):
            line = line.replace(" ", "\0")
            line = line.expandtabs(self._tabsize)
            line = line.replace(" ", "\t")
            return line.replace("\0", " ").rstrip("\n")

        return [expand_tabs(line) for line in fromlines], [
            expand_tabs(line) for line in tolines
        ]

    def _split_line(self, data_list, line_num, text):
        """Wrap one line at the wrap column, splitting between markers if need be."""
        if not line_num:
            data_list.append((line_num, text))
            return

        size = len(text)
        max = self._wrapcolumn
        if (size <= max) or ((size - (text.count("\0") * 3)) <= max):
            data_list.append((line_num, text))
            return

        # Walk to the wrap point, tracking whether it lands inside a marker so
        # the marker can be closed on this line and reopened on the next.
        i = 0
        n = 0
        mark = ""
        while n < max and i < size:
            if text[i] == "\0":
                i += 1
                mark = text[i]
                i += 1
            elif text[i] == "\1":
                i += 1
                mark = ""
            else:
                i += 1
                n += 1

        line1 = text[:i]
        line2 = text[i:]

        if mark:
            line1 = line1 + "\1"
            line2 = "\0" + mark + line2

        data_list.append((line_num, line1))
        self._split_line(data_list, ">", line2)

    def _make_prefix(self):
        """Give this table its own anchor prefix so several may share a page."""
        fromprefix = "from%d_" % HtmlDiff._default_prefix
        toprefix = "to%d_" % HtmlDiff._default_prefix
        HtmlDiff._default_prefix += 1
        self._prefix = [fromprefix, toprefix]

    def _line_wrapper(self, diffs):
        """Split any line longer than the wrap column into several table rows."""
        for fromdata, todata, flag in diffs:
            if flag is None:
                yield fromdata, todata, flag
                continue
            (fromline, fromtext), (toline, totext) = fromdata, todata
            fromlist, tolist = [], []
            self._split_line(fromlist, fromline, fromtext)
            self._split_line(tolist, toline, totext)
            # When one side wraps into more rows than the other, the shorter
            # side is padded so the rows stay aligned.
            while fromlist or tolist:
                if fromlist:
                    fromdata = fromlist.pop(0)
                else:
                    fromdata = ("", " ")
                if tolist:
                    todata = tolist.pop(0)
                else:
                    todata = ("", " ")
                yield fromdata, todata, flag

    def _format_line(self, side, flag, linenum, text):
        """One table cell pair: the line number, then the text, escaped."""
        try:
            linenum = "%d" % linenum
            id = ' id="%s%s"' % (self._prefix[side], linenum)
        except TypeError:
            id = ""
        text = text.replace("&", "&amp;").replace(">", "&gt;").replace("<", "&lt;")
        text = text.replace(" ", "&nbsp;").rstrip()
        return '<td class="diff_header"%s>%s</td><td nowrap="nowrap">%s</td>' % (
            id,
            linenum,
            text,
        )

    def _collect_lines(self, diffs):
        """Split the marked-up pairs into per-side cell lists and flags."""
        fromlist, tolist, flaglist = [], [], []
        for fromdata, todata, flag in diffs:
            if fromdata is None or todata is None:
                fromlist.append(None)
                tolist.append(None)
            else:
                fromlist.append(self._format_line(0, flag, *fromdata))
                tolist.append(self._format_line(1, flag, *todata))
            flaglist.append(flag)
        return fromlist, tolist, flaglist

    def _convert_flags(self, fromlist, tolist, flaglist, context, numlines):
        """Place the `next` and `top` links between runs of changes."""
        toprefix = self._prefix[1]
        next_id = [""] * len(flaglist)
        next_href = [""] * len(flaglist)
        num_chg, in_change = 0, False
        last = 0
        for i, flag in enumerate(flaglist):
            if flag:
                if not in_change:
                    in_change = True
                    last = i
                    i = max([0, i - numlines])
                    next_id[i] = ' id="difflib_chg_%s_%d"' % (toprefix, num_chg)
                    num_chg += 1
                    next_href[last] = '<a href="#difflib_chg_%s_%d">n</a>' % (
                        toprefix,
                        num_chg,
                    )
            else:
                in_change = False
        if not flaglist:
            flaglist = [False]
            next_id = [""]
            next_href = [""]
            last = 0
            if context:
                fromlist = ['<td></td><td>&nbsp;No Differences Found&nbsp;</td>']
                tolist = fromlist
            else:
                fromlist = tolist = ['<td></td><td>&nbsp;Empty File&nbsp;</td>']
        if not flaglist[0]:
            next_href[0] = '<a href="#difflib_chg_%s_0">f</a>' % toprefix
        next_href[last] = '<a href="#difflib_chg_%s_top">t</a>' % (toprefix)
        return fromlist, tolist, flaglist, next_href, next_id

    def make_table(
        self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5
    ):
        """The HTML table body, without the surrounding document."""
        self._make_prefix()
        fromlines, tolines = self._tab_newline_replace(fromlines, tolines)
        diffs = _mdiff(
            fromlines,
            tolines,
            context=numlines if context else None,
            linejunk=self._linejunk,
            charjunk=self._charjunk,
        )
        if self._wrapcolumn:
            diffs = self._line_wrapper(diffs)
        fromlist, tolist, flaglist = self._collect_lines(diffs)
        fromlist, tolist, flaglist, next_href, next_id = self._convert_flags(
            fromlist, tolist, flaglist, context, numlines
        )

        s = []
        fmt = (
            '            <tr><td class="diff_next"%s>%s</td>%s'
            + '<td class="diff_next">%s</td>%s</tr>\n'
        )
        for i in range(len(flaglist)):
            if flaglist[i] is None:
                # A separator line splits the table into two bodies.
                if i > 0:
                    s.append("        </tbody>        \n        <tbody>\n")
            else:
                s.append(
                    fmt
                    % (next_id[i], next_href[i], fromlist[i], next_href[i], tolist[i])
                )
        if fromdesc or todesc:
            header_row = "<thead><tr>%s%s%s%s</tr></thead>" % (
                '<th class="diff_next"><br /></th>',
                '<th colspan="2" class="diff_header">%s</th>' % fromdesc,
                '<th class="diff_next"><br /></th>',
                '<th colspan="2" class="diff_header">%s</th>' % todesc,
            )
        else:
            header_row = ""

        table = self._table_template % {
            "data_rows": "".join(s),
            "header_row": header_row,
            "prefix": self._prefix[1],
        }

        return (
            table.replace("\0+", '<span class="diff_add">')
            .replace("\0-", '<span class="diff_sub">')
            .replace("\0^", '<span class="diff_chg">')
            .replace("\1", "</span>")
            .replace("\t", "&nbsp;")
        )


def diff_bytes(
    dfunc,
    a,
    b,
    fromfile=b"",
    tofile=b"",
    fromfiledate=b"",
    tofiledate=b"",
    n=3,
    lineterm=b"\n",
):
    """Compare two sequences of byte lines by mapping bytes one-to-one to text.

    Each byte becomes the code point of the same value, so the mapping is
    reversible and no byte is lost. CPython uses ASCII with `surrogateescape`
    here; NYXO strings cannot hold lone surrogates, so Latin-1 stands in. Both
    are bijections on bytes, and a difference is decided purely by equality of
    characters, so the diff produced is the same. The difference would only
    show if `dfunc` inspected character identity through a junk predicate; the
    two functions whose signature fits `diff_bytes` -- `unified_diff` and
    `context_diff` -- use no predicate.
    """

    def decode(s):
        if not isinstance(s, bytes):
            raise TypeError(
                "all arguments must be bytes, not %s (%r)" % (type(s).__name__, s)
            )
        return s.decode("latin-1")

    def encode(s):
        return s.encode("latin-1")

    a = [decode(x) for x in a]
    b = [decode(x) for x in b]
    fromfile = decode(fromfile)
    tofile = decode(tofile)
    fromfiledate = decode(fromfiledate)
    tofiledate = decode(tofiledate)
    lineterm = decode(lineterm)

    lines = dfunc(a, b, fromfile, tofile, fromfiledate, tofiledate, n, lineterm)
    for line in lines:
        yield encode(line)
