"""Fixed-window rate limiter."""

from __future__ import annotations


class FixedWindowRateLimiter:
    """Allow at most `limit` calls within each `[start, start + window_seconds)` window."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.limit = limit
        self.window_seconds = window_seconds
        self._window_start: float | None = None
        self._count = 0

    def allow(self, now: float) -> bool:
        """Record a request at timestamp `now` and return True if allowed."""
        if self._window_start is None or (now - self._window_start) > self.window_seconds:
            self._window_start = now
            self._count = 0
        if self._count <= self.limit:
            self._count += 1
            return True
        return False
