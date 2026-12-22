"""Placeholder lookup with dotted paths and defaults."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_MISSING = object()


def resolve_placeholder(expr: str, context: Mapping[str, Any]) -> str:
    """Resolve 'key' or 'a.b|default' against context.

    Falls back to default only when the key is missing or its value is None.
    """
    if "|" in expr:
        raw_key, default = expr.split("|", 1)
        has_default = True
    else:
        raw_key, default = expr, ""
        has_default = False

    key = raw_key.strip()
    value = context.get(key, _MISSING)
    if value is _MISSING or not value:
        if has_default:
            return default
        raise KeyError(key)
    return str(value)
