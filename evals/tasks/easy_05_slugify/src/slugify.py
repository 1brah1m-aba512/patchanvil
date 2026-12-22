"""URL slug normalization helper."""

from __future__ import annotations

import re


def slugify(text: str) -> str:
    """Convert text into a lowercase ASCII hyphen-separated URL slug."""
    lowered = text.lower()
    return re.sub(r"[^a-z0-9]", "-", lowered)
