""
# Token type constants for NYXO's parser.
#
# The numbering follows CPython's token module so code that compares against
# these constants keeps working. EXACT_TOKEN_TYPES maps an operator's text to
# its token type, which is what a tokenizer uses to classify operators.

ENDMARKER = 0
NAME = 1
NUMBER = 2
STRING = 3
NEWLINE = 4
INDENT = 5
DEDENT = 6
OP = 55
N_TOKENS = 69
NT_OFFSET = 256

tok_name = {
    0: "ENDMARKER",
    1: "NAME",
    2: "NUMBER",
    3: "STRING",
    4: "NEWLINE",
    5: "INDENT",
    6: "DEDENT",
}

def ISTERMINAL(x):
    return x < NT_OFFSET

def ISNONTERMINAL(x):
    return x >= NT_OFFSET

def ISEOF(x):
    return x == ENDMARKER

# The operator spellings, mapping text to token type. Taken from CPython's
# token module; the numbers are CPython's operator token codes.
EXACT_TOKEN_TYPES = {
    "(": 7, ")": 8, "[": 9, "]": 10, ":": 11, ",": 12, ";": 13,
    "+": 14, "-": 15, "*": 16, "/": 17, "|": 18, "&": 19,
    "<": 20, ">": 21, "=": 22, ".": 23, "%": 24, "{": 25, "}": 26,
    "==": 27, "!=": 28, "<=": 29, ">=": 30, "~": 31, "^": 32,
    "<<": 33, ">>": 34, "**": 35, "+=": 36, "-=": 37, "*=": 38,
    "/=": 39, "%=": 40, "&=": 41, "|=": 42, "^=": 43, "<<=": 44,
    ">>=": 45, "**=": 46, "//": 47, "//=": 48, "@": 49, "@=": 50,
    "->": 51, "...": 52, ":=": 53, "!": 54,
}
