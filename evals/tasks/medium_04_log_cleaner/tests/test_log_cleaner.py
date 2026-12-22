from src.log_cleaner import parse_kv_line


def test_empty_line() -> None:
    assert parse_kv_line("") == {}


def test_unquoted_pairs() -> None:
    assert parse_kv_line("level=INFO code=200 latency_ms=14") == {
        "level": "INFO",
        "code": "200",
        "latency_ms": "14",
    }


def test_ignores_bare_tokens() -> None:
    assert parse_kv_line("2026-01-01 INFO service=api ok") == {"service": "api"}


def test_multiple_quoted_values_not_swallowed() -> None:
    line = 'level=INFO msg="user logged in" user="alice smith" code=200'
    assert parse_kv_line(line) == {
        "level": "INFO",
        "msg": "user logged in",
        "user": "alice smith",
        "code": "200",
    }


def test_empty_quoted_value() -> None:
    assert parse_kv_line('event="login" detail="" code=204') == {
        "event": "login",
        "detail": "",
        "code": "204",
    }
