"""Half-open integer interval set operations."""

from __future__ import annotations

from collections.abc import Sequence

Interval = tuple[int, int]


def merge_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    """Merge overlapping or adjacent half-open [start, end) intervals."""
    merged: list[Interval] = []
    for start, end in intervals:
        if start >= end:
            continue
        if not merged:
            merged.append((start, end))
            continue
        cur_start, cur_end = merged[-1]
        if start < cur_end:
            merged[-1] = (cur_start, end)
        else:
            merged.append((start, end))
    return merged


def subtract_interval(intervals: Sequence[Interval], cut: Interval) -> list[Interval]:
    """Subtract a half-open [start, end) interval from a collection of intervals."""
    cut_start, cut_end = cut
    normalized = merge_intervals(intervals)
    if cut_start >= cut_end:
        return normalized
    result: list[Interval] = []
    for start, end in normalized:
        if cut_end <= start or cut_start >= end:
            result.append((start, end))
        elif cut_start <= start and cut_end >= end:
            continue
        elif cut_start <= start:
            result.append((cut_end, end))
        elif cut_end >= end:
            result.append((start, cut_start))
    return result
