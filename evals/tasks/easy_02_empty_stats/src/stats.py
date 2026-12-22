"""Numeric summary statistics helpers."""

from __future__ import annotations

from collections.abc import Sequence


def median(values: Sequence[float]) -> float:
    """Return the median of values, or 0.0 if values is empty."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    return float(ordered[mid])


def moving_average(values: Sequence[float], window: int) -> list[float]:
    """Return simple moving averages for each contiguous window of values."""
    if window < 1:
        raise ValueError("window must be >= 1")
    if window > len(values):
        return []
    return [sum(values[i : i + window]) / window for i in range(len(values) - window + 1)]
