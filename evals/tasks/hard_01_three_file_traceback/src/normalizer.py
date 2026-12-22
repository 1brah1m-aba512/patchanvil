"""Temperature normalization pipeline."""

from __future__ import annotations

from src.parser import parse_temperature
from src.validator import validate_celsius


def normalize_to_celsius(raw: str) -> float:
    """Parse a temperature reading in C, F, or K and return validated Celsius."""
    value, unit = parse_temperature(raw)
    if unit == "F":
        celsius = (value - 32.0) * 5.0 / 9.0
    else:
        celsius = value - 273.15
    return validate_celsius(celsius)
