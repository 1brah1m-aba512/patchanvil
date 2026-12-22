import pytest
from src.normalizer import normalize_to_celsius


def test_fahrenheit_to_celsius() -> None:
    assert normalize_to_celsius("32F") == 0.0
    assert normalize_to_celsius("212F") == 100.0
    assert normalize_to_celsius("-40F") == -40.0


def test_kelvin_to_celsius() -> None:
    assert normalize_to_celsius("273.15K") == 0.0
    assert normalize_to_celsius("0K") == -273.15


def test_rejects_below_absolute_zero() -> None:
    for invalid in ("-300C", "-5K", "-500F"):
        with pytest.raises(ValueError, match="absolute zero"):
            normalize_to_celsius(invalid)


def test_rejects_invalid_format() -> None:
    for invalid in ("warm", "10X"):
        with pytest.raises(ValueError, match="Invalid temperature"):
            normalize_to_celsius(invalid)


def test_negative_celsius_valid() -> None:
    assert normalize_to_celsius("-10C") == -10.0


def test_positive_celsius_value() -> None:
    assert normalize_to_celsius("25C") == 25.0
