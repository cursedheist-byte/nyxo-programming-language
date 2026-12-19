""
# Python keyword utilities.
#
# The lists are NYXO's own: the lexer in nyx_frontend/token.rs decides what a
# keyword is, and these mirror it so `keyword.iskeyword` cannot disagree with
# the parser about a word.

kwlist = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
]

softkwlist = ["match", "case", "type", "_"]

def iskeyword(word):
    return word in kwlist

def issoftkeyword(word):
    return word in softkwlist
