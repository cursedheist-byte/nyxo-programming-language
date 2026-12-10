# Diagnostics currently emitted

Every diagnostic carries a stable `NYXnnnn` code, a severity, a message, at least one
labelled span, and optional notes. `nyxo check FILE` prints them with a caret line;
`nyxo run FILE` prints the same text and exits with status 1.

Codes are grouped by layer: `NYX0xxx` tool/usage, `NYX1xxx` source and lexing,
`NYX12xx` parsing. The specification reserves further ranges; only the codes below
exist in code today.

| Code | Layer | Emitted when |
| --- | --- | --- |
| `NYX0001` | CLI | The file cannot be read, or does not end in `.nyx`/`.py`. |
| `NYX1001` | Parser | A statement decorator appears in a `.py` file. |
| `NYX1002` | Parser | A decorated statement is followed by `;` on the same line. |
| `NYX1005` | Parser | More than one statement decorator precedes one statement. |
| `NYX1010` | Lexer | A tab and a space are mixed in the same indentation prefix. |
| `NYX1090` | Lexer/Parser | Nesting above 200 levels, or the parser stops making progress. |
| `NYX1091` | Lexer | More than 10,000,000 tokens in one file. |
| `NYX1201` | Parser | A token appeared where a name/atom was required. |
| `NYX1202` | Parser | A specific token was required and something else was found. |
| `NYX1203` | Lexer | A string literal reaches end of line/file without closing. |
| `NYX1204` | Lexer | A character that cannot start any token, or an invalid escape. |
| `NYX1205` | Parser | A numeric literal cannot be decoded (base prefix, float body). |
| `NYX1206` | Parser | The left side of an assignment is not assignable. |
| `NYX1207` | Parser | An integer literal does not fit in `i64`. |
| `NYX1209` | Parser | An annotated assignment has more than one target. |
| `NYX1211` | Parser | An imaginary (`1j`) literal is recognised but unsupported. |
| `NYX1212` | Parser | One name is bound twice inside a single pattern. |
| `NYX1213` | Parser | The alternatives of an OR pattern bind different names. |
| `NYX1214` | Parser | A case follows a pattern that always matches, so it is unreachable. |

## Runtime errors

Runtime failures do not use `NYXnnnn` codes yet. They print a Python-style
traceback with the NYXO exception class name, for example:

```text
Traceback (most recent call last):
  File examples\smoke.nyx, line 17, in Counter
TypeError: unsupported operand type(s) for +: 'int' and 'str'
  --> examples\smoke.nyx:17:5
```

The classes currently raised are `TypeError`, `ValueError`, `NameError`,
`AttributeError`, `IndexError`, `KeyError`, `ZeroDivisionError`, `OverflowError`,
`RecursionError`, `ImportError`, `NotImplementedError`, `RuntimeError` and
`SystemExit`. Unifying these with the `NYX2xxx` range is part of the error-model
work that depends on decision D7.

## Limits

* At most 100 diagnostics are kept per file; the rest are dropped.
* A step limit of 200,000,000 statement/expression evaluations stops runaway loops.
* Call depth is capped at 900 frames (`RecursionError`).
