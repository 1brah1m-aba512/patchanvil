import pytest
from src.pagination import paginate


def test_first_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=1, page_size=2) == [1, 2]


def test_second_and_last_page() -> None:
    items = [1, 2, 3, 4, 5]
    assert paginate(items, page=2, page_size=2) == [3, 4]
    assert paginate(items, page=3, page_size=2) == [5]


def test_empty_items_returns_empty_list() -> None:
    assert paginate([], page=1, page_size=5) == []


def test_out_of_range_page_returns_empty_list() -> None:
    assert paginate([1, 2], page=5, page_size=2) == []


def test_invalid_page_and_page_size_raise() -> None:
    with pytest.raises(ValueError):
        paginate([1, 2], page=0, page_size=2)
    with pytest.raises(ValueError):
        paginate([1, 2], page=1, page_size=0)
