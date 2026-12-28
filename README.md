<div align="center">

<img src="assets/icon.png" alt="PatchAnvil icon" width="96" height="96" />

# PatchAnvil

A compact, pure-Python test-driven bug-fixing CLI agent built on the Python 3.11+ standard library (`dependencies = []`) — no LangChain, CrewAI, or heavyweight frameworks.

[![CI](https://github.com/1brah1m-aba512/patchanvil/actions/workflows/ci.yml/badge.svg)](https://github.com/1brah1m-aba512/patchanvil/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-111827?style=flat-square&logo=python&logoColor=3776AB)
![Zero Dependencies](https://img.shields.io/badge/Runtime%20Deps-Zero-065F46?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-141%20Passing-111827?style=flat-square&logo=pytest&logoColor=0A9EDC)
[![License: MIT](https://img.shields.io/badge/License-MIT-111827?style=flat-square)](LICENSE)

</div>

`patchanvil` reproduces failing `pytest` checks, asks an LLM to inspect and edit source code through a strictly guarded toolbox, auto-verifies every edit with `pytest`, rolls back broken syntax or unapproved changes, and writes structured JSON + Markdown execution traces.

## Architecture

```mermaid
flowchart LR
    A[Baseline pytest] --> B[LLM Client<br/>Gemini / OpenRouter / Ollama / Mock]
    B --> C[Guarded Toolbox<br/>list / search / read / edit / test]
    C --> D[Auto-Verify pytest &<br/>Syntax Compile Rollback]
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
| **Step & Token Budget Caps** | `AgentConfig` enforces `max_steps`, `max_tokens` (default `None` / CLI `--max-tokens auto`, repo-aware `32,000–128,000` tokens, or an explicit integer `>= 1`), and `timeout_seconds` limits alongside bounded `read_file`, `search_code`, and `list_files` outputs. |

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
# (Or copy .env.example to .env and source it in your shell.)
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

Both `fix` and `eval` default to `--max-tokens auto` (`compute_auto_token_budget()`), which scales the budget from the initial prompt, tool schemas, and `--max-steps`, clamped to `32,000–128,000` tokens. Pass a positive integer (e.g., `--max-tokens 50000`) to override.

Traces are saved to `<repo>/.patchanvil/traces/` as `.json` and `.md` pairs unless `--no-trace` is passed (override location with `--trace-dir`).

Exit codes: `0` when tests pass, `1` when unresolved, `2` on configuration or `LLMError`.

### Inspect execution traces

```bash
# List saved traces in a directory (newest first)
uv run patchanvil trace /path/to/repo/.patchanvil/traces

# Render a trace as Markdown, unified diff only, or raw JSON
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z-a1b2c3.json
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z-a1b2c3.json --diff-only
uv run patchanvil trace /path/to/repo/.patchanvil/traces/run-20260101T000000Z-a1b2c3.json --raw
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
| `gemini` | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` | Google Generative Language REST API |
| `openrouter` | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` | `https://openrouter.ai/api/v1/chat/completions` |
| `ollama` | `OLLAMA_BASE_URL` (optional; no key required) | `qwen2.5-coder:7b` | `http://localhost:11434/v1/chat/completions` |
| `mock` (`eval` only) | None | `mock-demo` | Offline deterministic double |

The `ollama` provider also works with any local OpenAI-compatible server — such as `llama.cpp` (`llama-server`) — via `--base-url`.

API keys are passed in HTTP headers only, redirects and non-HTTP(S) schemes are blocked, and secrets (including URL-encoded variants and URL userinfo) are redacted (`[REDACTED]`) from HTTP and network error messages.

## Evaluation Suite & Benchmark

`evals/tasks/` contains **15 standalone failing Python repositories** (each with passing regression tests and failing bug tests):

- **Easy (5):** `easy_01_off_by_one` (pagination slice), `easy_02_empty_stats` (median edge cases), `easy_03_date_parser` (DD/MM/YYYY swap), `easy_04_rate_limiter` (window boundary), `easy_05_slugify` (hyphen collapsing).
- **Medium (5):** `medium_01_multi_file_contract` (discount unit mismatch), `medium_02_sqlite_ledger` (JOIN, NULL balance, debit sign), `medium_03_ttl_cache` (TTL + LRU expiry/recency), `medium_04_log_cleaner` (greedy regex & quotes), `medium_05_config_merge` (nested dict mutation).
- **Hard (5):** `hard_01_three_file_traceback` (temperature pipeline unit bug), `hard_02_interval_merge` (half-open interval merge/subtract), `hard_03_dag_scheduler` (false cycle on diamond graph), `hard_04_template_engine` (escaped braces, dotted keys, falsy defaults), `hard_05_expression_eval` (exponentiation & unary precedence).

### Single-Shot LLM vs. Agent Loop Results

Verified 15-task benchmark results across all three providers — two free-tier cloud APIs (`gemini-3.5-flash-lite` via Gemini API and `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter) plus a 100% offline local GPU model (`Qwen3.5-4B-Q4_K_M` via `llama.cpp`):

| Model (Provider) | Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` (Gemini API) | Single-Shot LLM | 8/15 (53.3%) | 1.0 | 1,079.0 | 0 |
| `gemini-3.5-flash-lite` (Gemini API) | **Agent Loop** | **15/15 (100.0%)** | 4.3 | 7,460.8 | 0 |
| `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter) | Single-Shot LLM | 9/15 (60.0%) | 1.0 | 2,164.6 | 1 |
| `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter) | **Agent Loop** | **15/15 (100.0%)** | **2.3** | **5,019.4** | 0 |
| `Qwen3.5-4B-Q4_K_M` (Local Offline — RTX 2050 4 GB VRAM, `llama.cpp`) | Single-Shot LLM | 5/15 (33.3%) | 1.0 | 1,202.1 | 0 |
| `Qwen3.5-4B-Q4_K_M` (Local Offline — RTX 2050 4 GB VRAM, `llama.cpp`) | **Agent Loop** | **13/15 (86.7%)** | 2.5 | 6,215.3 | 0 |

| Model | Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | Easy | 5/5 (100.0%) | 5/5 (100.0%) |
| `gemini-3.5-flash-lite` | Medium | 2/5 (40.0%) | 5/5 (100.0%) |
| `gemini-3.5-flash-lite` | Hard | 1/5 (20.0%) | **5/5 (100.0%)** |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Easy | 5/5 (100.0%) | 5/5 (100.0%) |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Medium | 3/5 (60.0%) | 5/5 (100.0%) |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Hard | 1/5 (20.0%) | **5/5 (100.0%)** |
| `Qwen3.5-4B-Q4_K_M` | Easy | 4/5 (80.0%) | 5/5 (100.0%) |
| `Qwen3.5-4B-Q4_K_M` | Medium | 0/5 (0.0%) | 4/5 (80.0%) |
| `Qwen3.5-4B-Q4_K_M` | Hard | 1/5 (20.0%) | **4/5 (80.0%)** |

Key takeaways:
- **All 3 providers verified end-to-end:** OpenRouter, Gemini API, and 100% offline local GPU (`llama.cpp` via `--provider ollama --base-url`) all run cleanly through the same zero-dependency loop.
- **Largest lift on the 4B local model (+53.4 pp):** PatchAnvil lifted `Qwen3.5-4B-Q4_K_M` from **5/15 (33.3%) → 13/15 (86.7%)** (Medium **0/5 → 4/5**, Hard **1/5 → 4/5**). A **2.55 GiB 4B model running 100% offline on a 4 GB laptop GPU** inside the closed loop beats both **550B Nemotron Single-Shot (`9/15 = 60.0%`)** and **Gemini 3.5 Flash-Lite Single-Shot (`8/15 = 53.3%`)** with zero internet or API keys — while both cloud models still top the board in the Agent Loop (`15/15`).
- **Scaffolding lift on Hard tasks:** Both cloud models reach **15/15 (100%)** in the agent loop, lifting Hard-tier pass rate from **1/5 (20%) → 5/5 (100%)** on both `gemini-3.5-flash-lite` and `nvidia/nemotron-3-ultra-550b-a55b:free` (overall: **53.3% → 100%** and **60.0% → 100%**, respectively).
- **Test-time compute vs. model scale:** The 550B `nvidia/nemotron-3-ultra-550b-a55b:free` reached 15/15 in **2.3 avg steps / 5,019.4 avg tokens**, whereas the smaller `gemini-3.5-flash-lite` used more test-time loop iterations (**4.3 avg steps / 7,460.8 avg tokens**) to reach the same 15/15 score.
- **Live guardrail enforcement:** Safety checks blocked 1 invalid/cheat edit attempt during the single-shot OpenRouter run on `medium_03_ttl_cache`.

### Methodology & Raw Reports

- Both cloud models ran across all 15 tasks with the default **60s** client timeout with zero timeouts or API errors.
- **Local offline GPU run (`Qwen3.5-4B-Q4_K_M`):** `NVIDIA GeForce RTX 2050 4 GB VRAM` (`3,197 / 4,096 MiB` used), `llama-server` b13723, CUDA 13.5, flags `--jinja -np 1 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -ngl 99` (~33–34 tok/s), `--timeout 180`, total wall time `34m 06s` (`2,046.2s`).
- **Local timeout disclosure:** Both Agent Loop failures (`medium_05_config_merge`, `hard_05_expression_eval`) were runaway reasoning-token generations hitting the 180s client timeout (`llm_error`) — the model passed **13/13** non-timeout tasks with zero wrong patches. Across those 13 non-timeout Agent Loop runs, averages were **2.9 steps / 7,171.5 tokens** (vs. `2.5` / `6,215.3` across all 15 tasks, where timed-out runs report `0`). In Single-Shot mode, 4 runs timed out (`easy_04_rate_limiter`, `hard_02_interval_merge`, `hard_04_template_engine`, `hard_05_expression_eval`); the 11 non-timeout runs averaged **1.0 step / 1,639.3 tokens** (vs. `1.0` / `1,202.1` across all 15 tasks).
- Full per-task Markdown reports: [evals/results/nemotron-3-ultra-free.md](evals/results/nemotron-3-ultra-free.md), [evals/results/gemini-3.5-flash-lite.md](evals/results/gemini-3.5-flash-lite.md), and [evals/results/local-qwen3.5-4b-q4km.md](evals/results/local-qwen3.5-4b-q4km.md).

<details>
<summary><strong>Example Run Output</strong> (<code>hard_01_three_file_traceback</code>)</summary>

Illustrative `patchanvil fix --yes` output matching the verified `nvidia/nemotron-3-ultra-550b-a55b:free` benchmark metrics (`2/8` steps, `4,090` tokens, `0` blocked edits) on `evals/tasks/hard_01_three_file_traceback`:

```text
$ uv run patchanvil fix evals/tasks/hard_01_three_file_traceback \
    --provider openrouter --model "nvidia/nemotron-3-ultra-550b-a55b:free" --yes
Status: passed (passed) | Model: nvidia/nemotron-3-ultra-550b-a55b:free
Steps: 2/8 | Tokens: 4090 | Blocked edits: 0 | Changes: applied
Trace: <repo>/.patchanvil/traces/run-20260101T000000Z-a1b2c3.json | <repo>/.patchanvil/traces/run-20260101T000000Z-a1b2c3.md

Patch diff:
--- a/src/normalizer.py
+++ b/src/normalizer.py
@@ -11,6 +11,8 @@
     value, unit = parse_temperature(raw)
     if unit == "F":
         celsius = (value - 32.0) * 5.0 / 9.0
+    elif unit == "K":
+        celsius = value - 273.15
     else:
-        celsius = value - 273.15
+        celsius = value
     return validate_celsius(celsius)
```

</details>

Reproduce all three runs:

```bash
uv run patchanvil eval --provider gemini --model gemini-3.5-flash-lite --delay 4
uv run patchanvil eval --provider openrouter --model "nvidia/nemotron-3-ultra-550b-a55b:free" --delay 4
uv run patchanvil eval --provider ollama --base-url http://127.0.0.1:8080 --model Qwen3.5-4B-Q4_K_M --timeout 180
```

## Real-World Open-Source Validation (SWE-bench Style)

To test generalization beyond the 15 synthetic tasks, we replayed real historical upstream bug commits in isolated `/tmp` checkouts by checking out `<SHA>~1` with only the upstream regression test applied.
Each run used `--dry-run` against an isolated external virtualenv passed via `--python`, keeping target repository environments clean.

| Repository & Commit | Baseline | Model | Result | Steps / Tokens | Notes |
| --- | --- | --- | --- | --- | --- |
| `pallets/click` (`f67c2bb` — *Fix short help abbreviation*) | 6 failed / 30 passed | `nvidia/nemotron-3-ultra-550b-a55b:free` | **PASS** | 5 / 22,928 | Solved in 38s; passed 36 targeted + 2,091 full-suite tests with 0 regressions. |
| `pallets/click` (`f67c2bb` — *Fix short help abbreviation*) | 6 failed / 30 passed | `gemini-3.5-flash-lite` | `budget_exhausted` | 8/8 / 43,919 | Hit step limit, illustrating model-capability boundaries on larger codebases. |
| `pallets/click` (`f67c2bb` — *Fix short help abbreviation*) | 6 failed / 30 passed | `Qwen3.5-4B-Q4_K_M` (Local RTX 2050, `--reasoning-budget 1024`) | `budget_exhausted` | 8/8 / 50,741 | Ran offline in 144s (`0` timeouts); localized & made 3 edits on exact line `src/click/utils.py:92`. |
| `pypa/packaging` (`31b2d01`, PR #1492 — *Collect includes from malformed groups*) | 2 failed / 43 passed | `nvidia/nemotron-3-ultra-550b-a55b:free` | **PASS** | 4 / 18,018 | 1-line fix semantically identical to the upstream maintainer's PR. |
| `pypa/packaging` (`31b2d01`, PR #1492 — *Collect includes from malformed groups*) | 2 failed / 43 passed | `gemini-3.5-flash-lite` | `budget_exhausted` | 8/8 / 56,539 | Hit step limit, illustrating model-capability boundaries on larger codebases. |
| `pypa/packaging` (`31b2d01`, PR #1492 — *Collect includes from malformed groups*) | 2 failed / 43 passed | `Qwen3.5-4B-Q4_K_M` (Local RTX 2050, `--reasoning-budget 1024`) | `budget_exhausted` | 8/8 / 61,120 | Ran offline in 204s (`0` timeouts); localized & made 3 edits on exact block `src/packaging/dependency_groups.py:272`. |

- **Methodology:** All 6 runs used `patchanvil fix --dry-run --max-steps 8` with isolated external `uv` venvs (`--python`) and verified `0`-byte rollback (`git diff src/`).
- **Local GPU setup:** `Qwen3.5-4B-Q4_K_M` ran on NVIDIA GeForce RTX 2050 (`3,196 / 4,096 MiB` VRAM) via `llama-server` b13723 (`--jinja -np 1 -c 16384 --reasoning-budget 1024`, ~31–34 tok/s). Adding `--reasoning-budget 1024` eliminated greedy-decoding (`temperature=0.0`) `<think>` runaway loops (5,700+ tokens) so both runs completed all 8 steps with `0` timeouts.
- **Capability curve across scale:** On the 15-task compact suite, the loop lifts all 3 models (`Nemotron 550B` `60% → 100%`, `Gemini 3.5 Flash-Lite` `53.3% → 100%`, local 4B `Qwen3.5-4B` `33.3% → 86.7%`). On large multi-thousand-test production libraries, smaller models reliably **localized** the exact faulty lines (`src/click/utils.py:92`, `src/packaging/dependency_groups.py:272`), while 550B reasoning (`Nemotron 3 Ultra`) closed the last mile to **2/2 (100%)** zero-regression patches.

## Design Tradeoffs & Limitations

- **Stdlib-only runtime:** Keeping `dependencies = []` trades away framework conveniences (built-in telemetry backends, provider SDK retries, and streaming UIs) in exchange for a small, auditable core with zero supply-chain bloat.
- **Process-level sandbox vs. OS isolation:** Subprocess execution with allowlisted env vars, `--rootdir`/`--confcutdir` confinement, and POSIX process-group kills prevents runaway loops and accidental secret leakage, but is not a container, VM, or seccomp boundary — only run against trusted repositories.
- **Single-run eval variance (`n=15`):** The benchmark captures one pass per model across 15 hand-crafted tasks; free-tier latency, sampling variance, and transient timeouts can shift individual pass rates without multi-trial averaging.
- **Python / `pytest` v1 scope:** Guardrails, pre-write `compile()` checks, and auto-verification assume Python source files tested by `pytest`, leaving other languages and test runners out of scope for v1.

## Project Layout

```text
.github/workflows/
  ci.yml         # GitHub Actions CI (Python 3.11 & 3.12, ruff + pytest)
assets/
  icon.png            # 256x256 transparent rounded-square icon
  social-preview.png  # 1280x640 GitHub social preview banner
src/patchanvil/
  sandbox.py     # Subprocess pytest runner with process-group timeouts & output caps
  tools.py       # Guarded Toolbox (list/search/read/edit/test) & baseline snapshots
  llm.py         # Protocol, MockLLMClient, GeminiClient, OpenAICompatibleClient, factory
  agent.py       # Bounded BugFixerAgent loop, auto-verify, and confirm_apply hook
  trace.py       # RunTrace / TraceStep serialization (JSON + Markdown)
  cli.py         # patchanvil fix / eval / trace CLI entry point
evals/
  benchmark.py   # Single-shot vs. agent benchmark runner & Markdown/JSON reporting
  tasks/         # 15 isolated bug-fix repositories (5 easy, 5 medium, 5 hard)
  results/       # Verified benchmark Markdown reports (Gemini, OpenRouter & Local Offline GPU)
tests/           # Offline deterministic unit and integration test suite
AGENTS.md        # Repository engineering rules, guardrails, and verification gates
LICENSE          # MIT License
```

## Development & Verification

```bash
uv run ruff check .
uv run pytest -v
```
