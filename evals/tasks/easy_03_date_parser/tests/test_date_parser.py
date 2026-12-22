from datetime import date

import pytest
from src.date_parser import parse_date


def test_iso_format() -> None:
    assert parse_date("2024-03-15") == date(2024, 3, 15)


def test_slash_symmetric_date() -> None:
    assert parse_date("05/05/2024") == date(2024, 5, 5)


def test_slash_dmy_format() -> None:
    assert parse_date("25/12/2024") == date(2024, 12, 25)


def test_slash_ambiguous_dmy_format() -> None:
    assert parse_date("03/11/2024") == date(2024, 11, 3)


def test_invalid_formats_raise() -> None:
    for bad in ("not-a-date", "2024/03/15", "32/01/2024"):
        with pytest.raises(ValueError):
            parse_date(bad)
