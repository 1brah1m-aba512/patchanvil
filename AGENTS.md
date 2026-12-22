# AGENTS.md — patchanvil

Repository engineering rules and verification gates for `patchanvil`.

## Principles

- **Pure Python runtime:** Zero external runtime dependencies in `src/patchanvil/`. Use the Python 3.11+ standard library only (no LangChain, CrewAI, or heavy agent frameworks).
- **Compact, human-owned core:** Keep `src/patchanvil/` clean, idiomatic, typed, and easy to read, reason about, and maintain (concise pure-Python stdlib package across 6 focused modules plus `__init__.py`).
- **Minimal dependencies:** Dev-only dependencies are limited to `pytest` and `ruff`.

## Layout

- `src/patchanvil/sandbox.py` — Subprocess `pytest` runner with process-group timeout and bounded output truncation.
- `src/patchanvil/tools.py` — Typed tools (`list_files`, `search_code`, `read_file`, `edit_file`, `run_tests`), guardrails, and baseline snapshots/rollback.
- `src/patchanvil/llm.py` — Provider protocol, `MockLLMClient`, `GeminiClient`, `OpenAICompatibleClient`, and factory.
- `src/patchanvil/agent.py` — Bounded `BugFixerAgent` loop, auto-verify, and `confirm_apply` hook.
- `src/patchanvil/trace.py` — `RunTrace` / `TraceStep` serialization (JSON + Markdown).
- `src/patchanvil/cli.py` — `patchanvil fix` / `eval` / `trace` CLI entry point.
- `evals/benchmark.py` — Single-shot vs. agent benchmark runner & Markdown/JSON reporting (`evals/tasks/`, `evals/results/`).
- `tests/` — Deterministic unit and integration tests requiring zero API keys.

## Non-Negotiable Guardrails

1. **Workspace confinement:** Resolve real paths (`Path.resolve()`) and reject empty paths, null bytes, absolute paths, `..` traversal, and symlinks escaping the target repository.
2. **Anti-cheat test lock:** Block `edit_file` from modifying test files (`tests/**`, `test_*.py`, `*_test.py`, `conftest.py`), config/startup files, and hardlinks to them, checking both logical and resolved paths.
3. **Bounded I/O & timeouts:** Enforce hard subprocess timeouts (with process-group kill on POSIX), bounded `read_file` line slices, capped search/list counts, and truncated test output.
4. **Budget caps:** Enforce explicit step, tool-call, and token limits in the agent loop.
5. **Automatic rollback:** Snapshot files before first edit; reject invalid Python syntax via pre-write `compile(..., "exec")` without mutating disk or snapshots, and support full rollback to baseline.

## Verification Gates

Run both checks and confirm they pass before committing any change:

```bash
uv run ruff check .
uv run pytest -v
```
