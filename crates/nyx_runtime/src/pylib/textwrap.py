"""Text wrapping and filling, after CPython's `textwrap`."""

_WHITESPACE = " \t\n\r\x0b\x0c"


def _is_space(ch):
    return ch in _WHITESPACE


def _is_word(ch):
    # The `\w` class: letters, digits and underscore.
    return ch.isalnum() or ch == "_"


def _is_letter(ch):
    # CPython's `[^\d\W]`: a word character that is not a digit.
    return _is_word(ch) and not ch.isdigit()


def _split_words(text, break_on_hyphens=True):
    """Split text into word and whitespace chunks, as `wordsep_re` does.

    Consecutive whitespace is one chunk. A word is broken after a hyphen only
    when the hyphen sits between letters (`goof-ball` -> `goof-`, `ball`), and
    an em dash between words is a chunk of its own.
    """
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        if _is_space(text[i]):
            j = i
            while j < n and _is_space(text[j]):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # A run of non-space characters, cut at a hyphen or em dash.
        m = i
        while m < n and not _is_space(text[m]):
            m += 1
        start = i
        while start < m:
            cut = _word_cut(text, start, m) if break_on_hyphens else m
            chunks.append(text[start:cut])
            start = cut
        i = m
    return chunks


def _word_cut(text, start, end):
    """The end of the next chunk inside the non-space run `text[start:end]`."""
    h = start
    while h < end:
        if text[h] == "-":
            # An em dash: word char before, `--`, word char after.
            if (
                h > start
                and h + 1 < end
                and text[h + 1] == "-"
                and _is_word(text[h - 1])
            ):
                k = h
                while k < end and text[k] == "-":
                    k += 1
                if k < end and _is_word(text[k]):
                    return h
            # A hyphenated word: letters on both sides.
            if (
                h > start
                and h + 1 < end
                and _is_letter(text[h - 1])
                and _is_letter(text[h + 1])
            ):
                return h + 1
        h += 1
    return end


class TextWrapper:
    """The options `wrap` and `fill` take, kept on an object."""

    def __init__(
        self,
        width=70,
        initial_indent="",
        subsequent_indent="",
        expand_tabs=True,
        replace_whitespace=True,
        fix_sentence_endings=False,
        break_long_words=True,
        drop_whitespace=True,
        break_on_hyphens=True,
        tabsize=8,
        *,
        max_lines=None,
        placeholder=" [...]",
    ):
        self.width = width
        self.initial_indent = initial_indent
        self.subsequent_indent = subsequent_indent
        self.expand_tabs = expand_tabs
        self.replace_whitespace = replace_whitespace
        self.fix_sentence_endings = fix_sentence_endings
        self.break_long_words = break_long_words
        self.drop_whitespace = drop_whitespace
        self.break_on_hyphens = break_on_hyphens
        self.tabsize = tabsize
        self.max_lines = max_lines
        self.placeholder = placeholder

    def _munge_whitespace(self, text):
        if self.expand_tabs:
            text = text.expandtabs(self.tabsize)
        if self.replace_whitespace:
            out = []
            for ch in text:
                if ch in _WHITESPACE:
                    out.append(" ")
                else:
                    out.append(ch)
            text = "".join(out)
        return text

    def _split(self, text):
        chunks = _split_words(text, self.break_on_hyphens)
        return [c for c in chunks if c]

    def _split_chunks(self, text):
        text = self._munge_whitespace(text)
        return self._split(text)

    def _handle_long_word(self, reversed_chunks, cur_line, cur_len, width):
        if width < 1:
            space_left = 1
        else:
            space_left = width - cur_len
        if self.break_long_words and space_left > 0:
            end = space_left
            chunk = reversed_chunks[-1]
            if self.break_on_hyphens and len(chunk) > space_left:
                hyphen = chunk.rfind("-", 0, space_left)
                if hyphen > 0:
                    for c in chunk[:hyphen]:
                        if c != "-":
                            end = hyphen + 1
                            break
            cur_line.append(chunk[:end])
            reversed_chunks[-1] = chunk[end:]
        elif not cur_line:
            cur_line.append(reversed_chunks.pop())

    def _wrap_chunks(self, chunks):
        lines = []
        if self.width <= 0:
            raise ValueError("invalid width %r (must be > 0)" % self.width)
        if self.max_lines is not None:
            if self.max_lines > 1:
                indent = self.subsequent_indent
            else:
                indent = self.initial_indent
            if len(indent) + len(self.placeholder.lstrip()) > self.width:
                raise ValueError("placeholder too large for max width")

        chunks.reverse()
        while chunks:
            cur_line = []
            cur_len = 0
            if lines:
                indent = self.subsequent_indent
            else:
                indent = self.initial_indent
            width = self.width - len(indent)

            if self.drop_whitespace and chunks[-1].strip() == "" and lines:
                del chunks[-1]

            while chunks:
                size = len(chunks[-1])
                if cur_len + size <= width:
                    cur_line.append(chunks.pop())
                    cur_len += size
                else:
                    break

            if chunks and len(chunks[-1]) > width:
                self._handle_long_word(chunks, cur_line, cur_len, width)
                cur_len = 0
                for piece in cur_line:
                    cur_len += len(piece)

            if self.drop_whitespace and cur_line and cur_line[-1].strip() == "":
                cur_len -= len(cur_line[-1])
                del cur_line[-1]

            if cur_line:
                fits_last = (
                    self.max_lines is None
                    or len(lines) + 1 < self.max_lines
                    or (
                        (
                            not chunks
                            or (
                                self.drop_whitespace
                                and len(chunks) == 1
                                and not chunks[0].strip()
                            )
                        )
                        and cur_len <= width
                    )
                )
                if fits_last:
                    lines.append(indent + "".join(cur_line))
                else:
                    while cur_line:
                        if (
                            cur_line[-1].strip()
                            and cur_len + len(self.placeholder) <= width
                        ):
                            cur_line.append(self.placeholder)
                            lines.append(indent + "".join(cur_line))
                            break
                        cur_len -= len(cur_line[-1])
                        del cur_line[-1]
                    else:
                        if lines:
                            prev_line = lines[-1].rstrip()
                            if len(prev_line) + len(self.placeholder) <= self.width:
                                lines[-1] = prev_line + self.placeholder
                                break
                        lines.append(indent + self.placeholder.lstrip())
                    break
        return lines

    def wrap(self, text):
        chunks = self._split_chunks(str(text))
        if self.fix_sentence_endings:
            self._fix_sentence_endings(chunks)
        return self._wrap_chunks(chunks)

    def _fix_sentence_endings(self, chunks):
        # `sentence_end_re` is `[a-z][.?!]["']?\Z`: add a second space after a
        # chunk that ends a sentence.
        i = 0
        while i < len(chunks) - 1:
            if chunks[i + 1] == " " and self._sentence_end(chunks[i]):
                chunks[i + 1] = "  "
                i += 2
            else:
                i += 1

    def _sentence_end(self, chunk):
        text = chunk
        if text[-1:] in ("\"", "'"):
            text = text[:-1]
        return (
            len(text) >= 2
            and text[-1] in ".!?"
            and text[-2].islower()
        )

    def fill(self, text):
        return "\n".join(self.wrap(text))


def wrap(text, width=70, **kwargs):
    w = TextWrapper(width=width, **kwargs)
    return w.wrap(text)


def fill(text, width=70, **kwargs):
    w = TextWrapper(width=width, **kwargs)
    return w.fill(text)


def shorten(text, width, **kwargs):
    # CPython shortens by whole words: one line, at most, filled by the same
    # wrapper the rest of the module uses, so word boundaries, placeholders and
    # indents behave identically.
    w = TextWrapper(width=width, max_lines=1, **kwargs)
    return w.fill(" ".join(str(text).strip().split()))


def dedent(text):
    lines = text.split("\n")
    indents = []
    for line in lines:
        if line.strip():
            indents.append(len(line) - len(line.lstrip()))
    if not indents:
        return text
    margin = min(indents)
    out = []
    for line in lines:
        if line.strip():
            out.append(line[margin:])
        else:
            out.append(line.lstrip())
    return "\n".join(out)


def indent(text, prefix, predicate=None):
    if predicate is None:
        def predicate(line):
            return line.strip()
    out = []
    for line in text.split("\n"):
        if predicate(line):
            out.append(prefix + line)
        else:
            out.append(line)
    return "\n".join(out)
