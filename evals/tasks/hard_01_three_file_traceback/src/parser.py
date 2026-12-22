"""Raw temperature string parser."""

from __future__ import annotations

import re

_TEMP_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*([CFKcfk])$")


def parse_temperature(raw: str) -> tuple[float, str]:
    """Parse a signed temperature reading like '-10.5C', '32F', or '300K'."""
    match = _TEMP_RE.fullmatch(raw.strip())
    if match is None:
        raise ValueError(f"Invalid temperature reading: {raw!r}")
    return float(match.group(1)), match.group(2).upper()
