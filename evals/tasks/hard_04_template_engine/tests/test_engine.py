import pytest
from src.engine import render
from src.lexer import TemplateSyntaxError


def test_plain_text() -> None:
    assert render("hello world", {}) == "hello world"


def test_simple_variable() -> None:
    assert render("hi {name}!", {"name": "Ada"}) == "hi Ada!"


def test_default_fallback_for_missing_top_level_key() -> None:
    assert render("hi {name|guest}", {}) == "hi guest"


def test_missing_key_without_default_raises() -> None:
    with pytest.raises(KeyError):
        render("hi {missing}", {})


def test_unclosed_brace_raises() -> None:
    with pytest.raises(TemplateSyntaxError):
        render("hi {name", {"name": "Ada"})


def test_escaped_braces() -> None:
    assert render("{{hello}} {name} }}", {"name": "world"}) == "{hello} world }"


def test_nested_dotted_key_and_default() -> None:
    ctx = {"user": {"profile": {"name": "Ada"}}}
    assert render("{user.profile.name} ({user.role|viewer})", ctx) == "Ada (viewer)"


def test_falsy_values_preserved() -> None:
    ctx = {"count": 0, "flag": False, "note": ""}
    assert render("{count|99}:{flag|yes}:{note|empty}", ctx) == "0:False:"
