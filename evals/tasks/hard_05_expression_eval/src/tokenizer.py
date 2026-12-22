"""Tokenizer for arithmetic expressions."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<NUMBER>\d+(?:\.\d+)?)
      | (?P<POW>\*\*)
      | (?P<OP>[+\-*/()])
    )
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str


def tokenize(expr: str) -> list[Token]:
    """Convert an arithmetic expression string into a list of tokens."""
    tokens: list[Token] = []
    pos = 0
    length = len(expr)
    while pos < length:
        if expr[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expr, pos)
        if match is None:
            raise ValueError(f"Unexpected character at position {pos}: {expr[pos]!r}")
        if match.group("NUMBER") is not None:
            tokens.append(Token("NUMBER", match.group("NUMBER")))
        elif match.group("POW") is not None:
            tokens.append(Token("POW", "**"))
        else:
            op = match.group("OP")
            tokens.append(Token(op, op))
        pos = match.end()
    return tokens
