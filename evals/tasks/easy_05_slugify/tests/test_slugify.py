from src.slugify import slugify


def test_simple_lowercase() -> None:
    assert slugify("hello world") == "hello-world"


def test_preserves_digits() -> None:
    assert slugify("python 3 11") == "python-3-11"


def test_empty_string() -> None:
    assert slugify("") == ""


def test_collapses_consecutive_separators() -> None:
    assert slugify("Hello,   World!") == "hello-world"


def test_strips_leading_and_trailing_hyphens() -> None:
    assert slugify("---Fast & Clean---") == "fast-clean"
