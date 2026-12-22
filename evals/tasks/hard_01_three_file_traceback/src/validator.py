"""Physical range validation for normalized Celsius temperatures."""

from __future__ import annotations

ABSOLUTE_ZERO_C = -273.15


def validate_celsius(celsius: float) -> float:
    """Reject temperatures strictly below absolute zero."""
    if celsius < ABSOLUTE_ZERO_C:
        raise ValueError(
            f"Temperature {celsius:.2f}C is below absolute zero ({ABSOLUTE_ZERO_C}C)"
        )
    return celsius
