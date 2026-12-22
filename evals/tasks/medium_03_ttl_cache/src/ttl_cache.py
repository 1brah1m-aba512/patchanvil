"""Bounded LRU cache with per-entry TTL."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """In-memory LRU cache where entries expire when clock() >= expires_at."""

    def __init__(
        self,
        capacity: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._items: OrderedDict[str, tuple[V, float]] = OrderedDict()

    def set(self, key: str, value: V) -> None:
        """Insert or update key with a refreshed TTL and most-recent position."""
        expires_at = self._clock() + self.ttl_seconds
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = (value, expires_at)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get(self, key: str) -> V | None:
        """Return cached value if present and unexpired, refreshing LRU order."""
        entry = self._items.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if self._clock() > expires_at:
            del self._items[key]
            return None
        return value
