from src.config_merge import deep_merge


def test_merges_flat_keys() -> None:
    assert deep_merge({"a": 1, "b": 2}, {"b": 3, "c": 4}) == {"a": 1, "b": 3, "c": 4}


def test_override_replaces_scalar_and_type_mismatch() -> None:
    defaults = {"db": {"host": "localhost", "port": 5432}}
    override = {"db": "disabled"}
    assert deep_merge(defaults, override) == {"db": "disabled"}


def test_deep_merge_combines_nested_keys() -> None:
    defaults = {"db": {"host": "localhost", "pool": {"min": 1, "max": 5}}}
    override = {"db": {"pool": {"max": 20}}}
    assert deep_merge(defaults, override) == {
        "db": {"host": "localhost", "pool": {"min": 1, "max": 20}}
    }


def test_does_not_mutate_defaults_nested_dict() -> None:
    defaults = {"db": {"host": "localhost", "port": 5432}}
    _ = deep_merge(defaults, {"db": {"port": 6432}})
    assert defaults == {"db": {"host": "localhost", "port": 5432}}


def test_returned_dict_isolated_from_override_mutation() -> None:
    override = {"tags": ["a"], "nested": {"enabled": True}}
    merged = deep_merge({}, override)
    merged["tags"].append("b")
    merged["nested"]["enabled"] = False
    assert override == {"tags": ["a"], "nested": {"enabled": True}}


def test_consecutive_calls_independent() -> None:
    defaults = {"db": {"host": "localhost", "options": {"ssl": False}}}
    first = deep_merge(defaults, {"db": {"options": {"ssl": True, "timeout": 5}}})
    second = deep_merge(defaults, {"db": {"host": "replica"}})
    assert first == {"db": {"host": "localhost", "options": {"ssl": True, "timeout": 5}}}
    assert second == {"db": {"host": "replica", "options": {"ssl": False}}}
