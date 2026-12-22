import pytest
from src.evaluator import evaluate


def test_basic_arithmetic_and_precedence() -> None:
    assert evaluate("2 + 3 * 4") == 14.0
    assert evaluate("10 - 6 / 2") == 7.0


def test_parentheses_override_precedence() -> None:
    assert evaluate("(2 + 3) * 4") == 20.0
    assert evaluate("(-2) ** 2") == 4.0


def test_unary_minus_in_sum() -> None:
    assert evaluate("-3 + 5") == 2.0
    assert evaluate("--3") == 3.0


def test_division_by_zero_raises() -> None:
    with pytest.raises(ZeroDivisionError):
        evaluate("5 / 0")


def test_invalid_syntax_raises() -> None:
    for bad in ("", "2 +", "2 @ 3", "(1 + 2"):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_power_is_right_associative() -> None:
    assert evaluate("2 ** 3 ** 2") == 512.0


def test_unary_minus_lower_than_power() -> None:
    assert evaluate("-2 ** 2") == -4.0
    assert evaluate("(-2) ** 2") == 4.0
    assert evaluate("2 ** -1") == 0.5
    assert evaluate("2 ** -3 ** 2") == 2 ** -9
