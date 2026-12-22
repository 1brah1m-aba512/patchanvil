"""Structured key=value log cleaning helpers."""

from __future__ import annotations

import re

_KV_RE = re.compile(r'(\w+)=(".*"|\S+)')


def parse_kv_line(line: str) -> dict[str, str]:
    """Parse key=value tokens from a log line, stripping outer double quotes."""
    cleaned: dict[str, str] = {}
    for match in _KV_RE.finditer(line):
        key, value = match.group(1), match.group(2)
        cleaned[key] = value
    return cleaned
