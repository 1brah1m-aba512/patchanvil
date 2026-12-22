"""Strict date string parser supporting ISO and European formats."""

from __future__ import annotations

import re
from datetime import date

_ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DMY_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def parse_date(raw: str) -> date:
    """Parse a date string in YYYY-MM-DD or DD/MM/YYYY format."""
    cleaned = raw.strip()
    if match := _ISO_RE.fullmatch(cleaned):
        year, month, day = (int(part) for part in match.groups())
        return date(year, month, day)
    if match := _DMY_RE.fullmatch(cleaned):
        day, month, year = (int(part) for part in match.groups())
        return date(year, day, month)
    raise ValueError(f"Unsupported date format: {raw!r}")
