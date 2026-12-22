import pytest
from src.ttl_cache import TTLCache


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_invalid_capacity_or_ttl_raises() -> None:
    with pytest.raises(ValueError):
        TTLCache(0, 5.0)
    with pytest.raises(ValueError):
        TTLCache(2, 0.0)


def test_set_and_get_before_expiry() -> None:
    clock = FakeClock(10.0)
    cache: TTLCache[str] = TTLCache(2, 5.0, clock=clock)
    cache.set("a", "alpha")
    clock.now = 14.9
    assert cache.get("a") == "alpha"


def test_returns_none_after_expiry() -> None:
    clock = FakeClock(0.0)
    cache: TTLCache[str] = TTLCache(2, 5.0, clock=clock)
    cache.set("a", "alpha")
    clock.now = 6.0
    assert cache.get("a") is None


def test_expired_at_exact_boundary() -> None:
    clock = FakeClock(0.0)
    cache: TTLCache[str] = TTLCache(2, 5.0, clock=clock)
    cache.set("a", "alpha")
    clock.now = 5.0
    assert cache.get("a") is None


def test_get_refreshes_lru_order_before_eviction() -> None:
    clock = FakeClock(0.0)
    cache: TTLCache[int] = TTLCache(2, 60.0, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3
