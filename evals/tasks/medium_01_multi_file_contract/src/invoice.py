"""Invoice total computation."""

from __future__ import annotations

from collections.abc import Sequence

from src.discounts import discount_rate
from src.pricing import apply_discount


def compute_invoice_total(
    items: Sequence[tuple[float, int]],
    promo_code: str | None = None,
    tax_rate: float = 0.0,
) -> float:
    """Compute final invoice total from (unit_price, quantity) pairs."""
    subtotal = sum(price * qty for price, qty in items)
    rate = discount_rate(promo_code) if promo_code else 0.0
    discounted = apply_discount(subtotal, rate)
    return round(discounted * (1.0 + tax_rate), 2)
