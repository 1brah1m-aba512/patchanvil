import pytest
from src.scheduler import CycleError, topo_sort


def _assert_valid_order(
    nodes: list[str], edges: list[tuple[str, str]], order: list[str]
) -> None:
    assert set(order) == set(nodes)
    assert len(order) == len(nodes)
    pos = {node: idx for idx, node in enumerate(order)}
    for src, dst in edges:
        assert pos[src] < pos[dst]


def test_empty_graph() -> None:
    assert topo_sort([], []) == []


def test_linear_chain() -> None:
    nodes = ["a", "b", "c"]
    edges = [("a", "b"), ("b", "c")]
    _assert_valid_order(nodes, edges, topo_sort(nodes, edges))


def test_detects_self_loop() -> None:
    with pytest.raises(CycleError):
        topo_sort(["a"], [("a", "a")])


def test_detects_indirect_cycle() -> None:
    with pytest.raises(CycleError):
        topo_sort(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])


def test_diamond_dag_no_false_cycle() -> None:
    nodes = ["a", "b", "c", "d"]
    edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    _assert_valid_order(nodes, edges, topo_sort(nodes, edges))


def test_shared_dependency_dag() -> None:
    nodes = ["init", "compile", "lint", "test", "package"]
    edges = [
        ("init", "compile"),
        ("init", "lint"),
        ("compile", "test"),
        ("lint", "test"),
        ("test", "package"),
        ("compile", "package"),
    ]
    _assert_valid_order(nodes, edges, topo_sort(nodes, edges))
