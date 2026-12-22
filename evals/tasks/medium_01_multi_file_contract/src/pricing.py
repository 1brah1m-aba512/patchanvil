"""Pricing calculation helpers."""

from __future__ import annotations


def apply_discount(subtotal: float, rate: float) -> float:
    """Apply a fractional discount rate in [0.0, 1.0] to subtotal."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"discount rate must be between 0.0 and 1.0, got {rate}")
    return round(subtotal * (1.0 - rate), 2)
