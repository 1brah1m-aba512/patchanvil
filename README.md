# patchanvil

A compact, pure-Python test-driven bug-fixing CLI agent built on the Python 3.11+ standard library (`dependencies = []`) — no LangChain, CrewAI, or heavyweight frameworks.

`patchanvil` reproduces failing `pytest` checks, asks an LLM to inspect and edit source code through a strictly guarded toolbox, auto-verifies every edit with `pytest`, rolls back broken syntax or unapproved changes, and writes structured JSON + Markdown execution traces.

## Architecture

```mermaid
flowchart LR
    A[Baseline pytest] --> B[LLM Client<br/>Gemini / OpenRouter / Ollama / Mock]
    B --> C[Guarded Toolbox<br/>list / search / read / edit / test]
    C --> D[Auto-Verify pytest &<br/>AST Syntax Rollback]
    D -->|Still failing & budget left| B
    D -->|Verified pass| E[Diff Approval<br/>Interactive / --yes / --dry-run]
    D -->|Budget exhausted| F[Rollback to Baseline]
    E --> G[JSON & Markdown Trace]
    F --> G
```

## Non-Negotiable Safety Guardrails

| Guardrail | Mechanism |
| --- | --- |
| **Workspace Confinement** | `Path.resolve()` checks reject empty paths, null bytes, absolute paths, `..` traversal, and symlinks escaping the target repository. |
| **Anti-Cheat Test & Config Lock** | `edit_file` blocks modifications to `tests/**`, `test/**`, `testing/**`, `test_*.py`, `*_test.py`, `*_tests.py`, `test.py`, `tests.py`, `conftest.py`, pytest/build/startup configs (`pyproject.toml`, `pytest.ini`, `sitecustomize.py`, `*.pth`, etc.), and hardlinks to them using both logical and resolved paths. |
| **Secret & Env Isolation** | Repository tools block `.env*` (except `.env.example`/`.sample`/`.template`), private keys, `.git/`, and `.patchanvil/`; `pytest` runs with an allowlisted environment and `--rootdir`/`--confcutdir` confinement. |
| **`pytest` Flag-Injection Defense** | Test targets are validated as repo-relative, prefixed with `./` if starting with `-`, and passed after `--` so targets cannot inject CLI flags. |
| **Process-Group Timeouts** | Each `pytest` run executes in its own POSIX session (`start_new_session=True`), drains pipes via bounded reader threads, kills the entire process group on timeout or interrupt, and caps combined output (40% head / 60% tail). |
| **Two-Level Snapshot Rollback** | Original bytes are captured before the first edit. Pre-write Python `compile()` checks reject invalid syntax without mutating disk or snapshots; dry-runs, declined diffs, and exhausted/aborted runs restore the full baseline. |
| **Step & Token Budget Caps** | `AgentConfig` enforces explicit `max_steps`, `max_tokens`, and `timeout_seconds` limits alongside bounded `read_file`, `search_code`, and `list_files` outputs. |

> Note: v1 runs `pytest` locally as a subprocess without OS container or seccomp isolation. Only run `patchanvil` against repositories whose code and tests you trust.

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run patchanvil --help
```

### Fix a failing repository

```bash
# Interactive mode (default): shows verified diff and prompts [y/N]
export GEMINI_API_KEY="your-key"
uv run patchanvil fix /path/to/repo

# Dry-run: verify fix, print diff, always roll back disk
uv run patchanvil fix /path/to/repo --dry-run

# Auto-apply verified patch without prompting
uv run patchanvil fix /path/to/repo --yes --test-target tests/test_billing.py

# Use OpenRouter or local Ollama
export OPENROUTER_API_KEY="your-key"
uv run patchanvil fix /path/to/repo --provider openrouter --model google/gemini-2.5-flash
uv run patchanvil fix /path/to/repo --provider ollama --model qwen2.5-coder:7b
```

Traces are saved to `<repo>/.patchanvil/traces/` as `.json` and `.md` pairs unless `--no-trace` is passed (override location with `--trace-dir`).

Exit codes: `0` when tests pass, `1` when unresolved, `2` on configuration or `LLMError`.

### Inspect execution traces

```bash
# List saved traces in a directory (newest first)
uv run patchanvil trace /path/to/repo/.patchanvil/traces

# Render a trace as Markdown, unified diff only, or raw JSON
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z.json
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z.json --diff-only
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z.json --raw
```

### Run the evaluation benchmark

```bash
# Offline smoke test with the deterministic mock provider
uv run patchanvil eval --provider mock --task easy_01_off_by_one

# Live run across all 15 tasks (use --delay for free-tier RPM pacing)
uv run patchanvil eval \
  --provider gemini \
  --delay 4 \
  --output benchmark_report.md \
  --json-output benchmark_report.json
```

## Providers

| Provider | Environment Variable | Default Model | Default Endpoint |
| --- | --- | --- | --- |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` | Google Generative Language REST API |
| `openrouter` | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` | `https://openrouter.ai/api/v1/chat/completions` |
| `ollama` | `OLLAMA_BASE_URL` (optional; no key required) | `qwen2.5-coder:7b` | `http://localhost:11434/v1/chat/completions` |
| `mock` (`eval` only) | None | `mock-demo` | Offline deterministic double |

API keys are passed in HTTP headers only, redirects and non-HTTP(S) schemes are blocked, and secrets (including URL-encoded variants and URL userinfo) are redacted (`[REDACTED]`) from HTTP and network error messages.

## Evaluation Suite & Benchmark

`evals/tasks/` contains **15 standalone failing Python repositories** (each with passing regression tests and failing bug tests):

- **Easy (5):** `easy_01_off_by_one` (pagination slice), `easy_02_empty_stats` (median edge cases), `easy_03_date_parser` (DD/MM/YYYY swap), `easy_04_rate_limiter` (window boundary), `easy_05_slugify` (hyphen collapsing).
- **Medium (5):** `medium_01_multi_file_contract` (discount unit mismatch), `medium_02_sqlite_ledger` (JOIN, NULL balance, debit sign), `medium_03_ttl_cache` (TTL + LRU expiry/recency), `medium_04_log_cleaner` (greedy regex & quotes), `medium_05_config_merge` (nested dict mutation).
- **Hard (5):** `hard_01_three_file_traceback` (temperature pipeline unit bug), `hard_02_interval_merge` (half-open interval merge/subtract), `hard_03_dag_scheduler` (false cycle on diamond graph), `hard_04_template_engine` (escaped braces, dotted keys, falsy defaults), `hard_05_expression_eval` (exponentiation & unary precedence).

### Single-Shot LLM vs. Agent Loop Results

> Benchmark numbers are intentionally left blank until a live provider run is completed. Generate real results with the `patchanvil eval` command above and paste the generated table below.

| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- |
| Single-Shot LLM | _Pending live benchmark run_ | _TBD_ | _TBD_ | _TBD_ |
| Agent Loop | _Pending live benchmark run_ | _TBD_ | _TBD_ | _TBD_ |

| Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- |
| Easy | _TBD — run live eval_ | _TBD — run live eval_ |
| Medium | _TBD — run live eval_ | _TBD — run live eval_ |
| Hard | _TBD — run live eval_ | _TBD — run live eval_ |

## Project Layout

```text
src/patchanvil/
  sandbox.py   # Subprocess pytest runner with process-group timeouts & output caps
  tools.py     # Guarded Toolbox (list/search/read/edit/test) & baseline snapshots
  llm.py       # Protocol, MockLLMClient, GeminiClient, OpenAICompatibleClient, factory
  agent.py     # Bounded BugFixerAgent loop, auto-verify, and confirm_apply hook
  trace.py     # RunTrace / TraceStep serialization (JSON + Markdown)
  cli.py       # patchanvil fix / eval / trace CLI entry point
evals/
  benchmark.py # Single-shot vs. agent benchmark runner & Markdown/JSON reporting
  tasks/       # 15 isolated bug-fix repositories (5 easy, 5 medium, 5 hard)
tests/         # Offline deterministic unit and integration test suite
```

## Development & Verification

```bash
uv run ruff check .
uv run pytest -v
```
