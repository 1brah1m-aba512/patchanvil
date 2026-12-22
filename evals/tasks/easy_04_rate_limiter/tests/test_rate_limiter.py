import pytest
from src.rate_limiter import FixedWindowRateLimiter


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        FixedWindowRateLimiter(0, 10.0)
    with pytest.raises(ValueError):
        FixedWindowRateLimiter(3, 0.0)


def test_allows_within_limit() -> None:
    limiter = FixedWindowRateLimiter(limit=3, window_seconds=10.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(1.0) is True
    assert limiter.allow(2.0) is True


def test_blocks_request_over_limit() -> None:
    limiter = FixedWindowRateLimiter(limit=3, window_seconds=10.0)
    assert [limiter.allow(float(t)) for t in range(4)] == [True, True, True, False]


def test_resets_strictly_after_window() -> None:
    limiter = FixedWindowRateLimiter(limit=2, window_seconds=10.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(1.0) is True
    assert limiter.allow(11.0) is True


def test_resets_at_exact_window_boundary() -> None:
    limiter = FixedWindowRateLimiter(limit=2, window_seconds=10.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(1.0) is True
    assert limiter.allow(9.9) is False
    assert limiter.allow(10.0) is True
