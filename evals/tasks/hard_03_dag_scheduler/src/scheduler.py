"""DAG topological scheduler with cycle detection."""

from __future__ import annotations

from collections.abc import Sequence


class CycleError(ValueError):
    """Raised when a dependency graph contains a directed cycle."""


def topo_sort(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> list[str]:
    """Return a topological ordering where edge (u, v) places u before v."""
    node_set = set(nodes)
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    for src, dst in edges:
        if src not in node_set or dst not in node_set:
            raise ValueError(f"Unknown node in edge ({src!r}, {dst!r})")
        adjacency[src].append(dst)

    visited: set[str] = set()
    order: list[str] = []

    def dfs(node: str) -> None:
        if node in visited:
            raise CycleError(f"Cycle detected involving node {node!r}")
        visited.add(node)
        for nxt in adjacency[node]:
            dfs(nxt)
        order.append(node)

    for node in nodes:
        if node not in visited:
            dfs(node)

    order.reverse()
    return order
