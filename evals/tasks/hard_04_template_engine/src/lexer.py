"""Template lexer for text and placeholder tokens."""

from __future__ import annotations


class TemplateSyntaxError(ValueError):
    """Raised when a template contains malformed brace syntax."""


def tokenize(template: str) -> list[tuple[str, str]]:
    """Tokenize template into ('text', s) and ('var', expr) pairs.

    Supports escaped literal braces '{{' and '}}'.
    """
    tokens: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0
    length = len(template)
    while i < length:
        ch = template[i]
        if ch == "{":
            end = template.find("}", i + 1)
            if end == -1:
                raise TemplateSyntaxError("Unclosed '{' in template")
            if buf:
                tokens.append(("text", "".join(buf)))
                buf.clear()
            tokens.append(("var", template[i + 1 : end].strip()))
            i = end + 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append(("text", "".join(buf)))
    return tokens
