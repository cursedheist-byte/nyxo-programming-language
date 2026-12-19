
def _munge_whitespace(text, replace_whitespace, drop_whitespace):
    if replace_whitespace:
        for ch in ("\t", "\n", "\x0b", "\x0c", "\r"):
            text = text.replace(ch, " ")
    if drop_whitespace:
        lines = []
        for line in text.split("\n"):
            lines.append(line.rstrip())
        text = "\n".join(lines)
    return text


def _split_chunks(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i
        if ch == " ":
            while j < n and text[j] == " ":
                j += 1
        else:
            while j < n and text[j] != " ":
                j += 1
        chunks.append(text[i:j])
        i = j
    return chunks


def _handle_long_word(chunks, cur_line, cur_len, width,
                      break_long_words=True, break_on_hyphens=True):
    if width < 1:
        space_left = 1
    else:
        space_left = width - cur_len
    chunk = chunks[0]
    if break_long_words:
        end = space_left
        if break_on_hyphens and len(chunk) > space_left:
            hyphen = chunk.rfind("-", 0, space_left)
            if hyphen > 0:
                only_hyphens = True
                for c in chunk[:hyphen]:
                    if c != "-":
                        only_hyphens = False
                if not only_hyphens:
                    end = hyphen + 1
        cur_line.append(chunk[:end])
        chunks[0] = chunk[end:]
    elif not cur_line:
        cur_line.append(chunks[0])
        del chunks[0]


def wrap(text, width=70, initial_indent="", subsequent_indent="",
         expand_tabs=True, replace_whitespace=True, fix_sentence_endings=False,
         break_long_words=True, drop_whitespace=True, break_on_hyphens=True,
         max_lines=None, placeholder=" [...]"):
    if width <= 0:
        raise ValueError("invalid width %r (must be > 0)" % width)
    text = _munge_whitespace(str(text), replace_whitespace, drop_whitespace)
    if expand_tabs:
        text = text.expandtabs()
    if drop_whitespace:
        text = text.strip()
    chunks = _split_chunks(text)
    lines = []
    indent = initial_indent
    while chunks:
        if drop_whitespace and chunks[0] == " " and lines:
            del chunks[0]
            if not chunks:
                break
        cur_line = []
        cur_len = 0
        limit = width - len(indent)
        while chunks:
            piece = chunks[0]
            if cur_len + len(piece) <= limit:
                cur_line.append(piece)
                cur_len += len(piece)
                del chunks[0]
            else:
                break
        if chunks and len(chunks[0]) > limit:
            _handle_long_word(chunks, cur_line, cur_len, limit,
                              break_long_words, break_on_hyphens)
        if drop_whitespace and cur_line and cur_line[-1] == " ":
            del cur_line[-1]
        if cur_line:
            lines.append(indent + "".join(cur_line))
            indent = subsequent_indent
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:width - len(placeholder)].rstrip() + placeholder
    return lines


def fill(text, width=70, **kwargs):
    return "\n".join(wrap(text, width, **kwargs))


def shorten(text, width, **kwargs):
    text = " ".join(str(text).split())
    if len(text) <= width:
        return text
    placeholder = kwargs.get("placeholder", " [...]")
    return text[:width - len(placeholder)].rstrip() + placeholder


def dedent(text):
    lines = text.split("\n")
    indents = []
    for line in lines:
        if line.strip():
            indents.append(len(line) - len(line.lstrip()))
    if not indents:
        return text
    margin = min(indents)
    if margin == 0:
        return text
    out = []
    for line in lines:
        if line.strip():
            out.append(line[margin:])
        else:
            out.append(line.strip())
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
class TextWrapper:
    """The options `wrap` and `fill` take, kept on an object.

    The module functions are the engine; this class holds the settings and
    forwards to them, which is what lets `textwrap.wrap` and
    `TextWrapper().wrap` agree.
    """

    def __init__(self, width=70, initial_indent="", subsequent_indent="",
                 expand_tabs=True, replace_whitespace=True, drop_whitespace=True,
                 break_long_words=True, break_on_hyphens=True,
                 max_lines=None, placeholder=" [...]"):
        self.width = width
        self.initial_indent = initial_indent
        self.subsequent_indent = subsequent_indent
        self.expand_tabs = expand_tabs
        self.replace_whitespace = replace_whitespace
        self.drop_whitespace = drop_whitespace
        self.break_long_words = break_long_words
        self.break_on_hyphens = break_on_hyphens
        self.max_lines = max_lines
        self.placeholder = placeholder

    def wrap(self, text):
        # A method that shares a name with a module function resolves the bare
        # name to itself, so the module object is used to reach the function.
        import textwrap as _tw
        return _tw.wrap(
            text,
            self.width,
            initial_indent=self.initial_indent,
            subsequent_indent=self.subsequent_indent,
            expand_tabs=self.expand_tabs,
            replace_whitespace=self.replace_whitespace,
            drop_whitespace=self.drop_whitespace,
            break_long_words=self.break_long_words,
            break_on_hyphens=self.break_on_hyphens,
            max_lines=self.max_lines,
            placeholder=self.placeholder,
        )

    def fill(self, text):
        return "\n".join(self.wrap(text))
