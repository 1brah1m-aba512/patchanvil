"""Mini template rendering engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.lexer import tokenize
from src.resolver import resolve_placeholder


def render(template: str, context: Mapping[str, Any]) -> str:
    """Render template using context mappings."""
    parts: list[str] = []
    for kind, value in tokenize(template):
        if kind == "text":
            parts.append(value)
        else:
            parts.append(resolve_placeholder(value, context))
    return "".join(parts)
