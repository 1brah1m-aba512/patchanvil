# AGENTS.md — patchanvil

Repository engineering rules and verification gates for `patchanvil`.

## Principles

- **Pure Python runtime:** Zero external runtime dependencies in `src/patchanvil/`. Use the Python 3.11+ standard library only (no LangChain, CrewAI, or heavy agent frameworks).
- **Compact, human-owned core:** Keep `src/patchanvil/` clean, idiomatic, typed, and small (~700–1,000 LOC total across the project) so every file is easy to read, reason about, and explain.
- **Minimal dependencies:** Dev-only dependencies are limited to `pytest` and `ruff`.

## Layout

- `src/patchanvil/sandbox.py` — Subprocess `pytest` runner with process-group timeout and bounded output truncation.
- `src/patchanvil/tools.py` — Typed tools (`list_files`, `search_code`, `read_file`, `edit_file`, `run_tests`), guardrails, and baseline snapshots/rollback.
- Planned modules: `llm.py`, `agent.py`, `trace.py`, `cli.py`.
- `tests/` — Deterministic unit and integration tests requiring zero API keys.

## Non-Negotiable Guardrails

1. **Workspace confinement:** Resolve real paths (`Path.resolve()`) and reject empty paths, null bytes, absolute paths, `..` traversal, and symlinks escaping the target repository.
2. **Anti-cheat test lock:** Block `edit_file` from modifying test files (`tests/**`, `test_*.py`, `*_test.py`, `conftest.py`), checking both logical and resolved paths.
3. **Bounded I/O & timeouts:** Enforce hard subprocess timeouts (with process-group kill on POSIX), bounded `read_file` line slices, capped search/list counts, and truncated test output.
4. **Budget caps:** Enforce explicit step, tool-call, and token limits in the agent loop.
5. **Automatic rollback:** Snapshot files before first edit; immediately restore prior content on invalid Python syntax (`ast.parse`) and support full rollback to baseline.

## Verification Gates

Run both checks and confirm they pass before committing any change:

```bash
uv run pytest
uv run ruff check .
```
