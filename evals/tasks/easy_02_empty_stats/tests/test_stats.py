import pytest
from src.stats import median, moving_average


def test_median_empty_returns_zero() -> None:
    assert median([]) == 0.0


def test_median_even_length() -> None:
    assert median([10, 2, 4, 8]) == 6.0


def test_median_odd_length() -> None:
    assert median([9, 1, 5]) == 5.0


def test_moving_average_basic() -> None:
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


def test_moving_average_window_larger_than_data() -> None:
    assert moving_average([1, 2], 5) == []


def test_moving_average_invalid_window_raises() -> None:
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], 0)
