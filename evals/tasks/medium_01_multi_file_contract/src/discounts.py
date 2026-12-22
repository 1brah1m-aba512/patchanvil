"""Promo code discount lookup."""

from __future__ import annotations

_PROMO_DISCOUNTS: dict[str, float] = {
    "SAVE10": 10.0,
    "SAVE25": 25.0,
    "HALF": 50.0,
}


def discount_rate(code: str) -> float:
    """Return the discount rate for a promo code as a fraction in [0.0, 1.0]."""
    return _PROMO_DISCOUNTS.get(code.strip().upper(), 0.0)
