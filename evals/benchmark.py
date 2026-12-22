"""Benchmark harness comparing single-shot LLM edits against BugFixerAgent."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from patchanvil.agent import TOOL_DEFINITIONS, AgentConfig, BugFixerAgent
from patchanvil.llm import (
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    MockLLMClient,
    TokenUsage,
    ToolCall,
    create_llm_client,
)
from patchanvil.tools import (
    GuardrailError,
    Toolbox,
    is_protected_test_path,
    resolve_repo_path,
)

SINGLE_SHOT_MODE = "single_shot"
AGENT_MODE = "agent"
_TIER_ORDER = {"easy": 0, "medium": 1, "hard": 2}
_VALID_TIERS = frozenset(_TIER_ORDER)
_DEFAULT_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
_COPY_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache")
_PY_PATH_RE = re.compile(r"[A-Za-z0-9_./-]+\.py")
_NON_FATAL_EDIT_ERRORS = (
    ValueError,
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
    TypeError,
)
_SINGLE_SHOT_SYSTEM_PROMPT = (
    "You are a bug-fixing assistant operating in single-shot mode. "
    "You have ONE turn to fix the failing pytest tests using edit_file on source code only. "
    "Never modify test files."
)

EDIT_FILE_TOOL_DEF: dict[str, Any] = next(
    tool for tool in TOOL_DEFINITIONS if tool["name"] == "edit_file"
)


@dataclass(frozen=True)
class EvalTask:
    id: str
    tier: str
    title: str
    description: str
    path: Path


@dataclass(frozen=True)
class TaskRunOutcome:
    task_id: str
    tier: str
    mode: str
    passed: bool
    status: str
    steps: int
    tokens: int
    blocked_edits: int
    duration_seconds: float


@dataclass(frozen=True)
class BenchmarkReport:
    model: str
    outcomes: list[TaskRunOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "outcomes": [asdict(outcome) for outcome in self.outcomes],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _load_task_meta(task_dir: Path) -> tuple[str, str]:
    meta_path = task_dir / "task.json"
    if not meta_path.is_file():
        return task_dir.name, "unknown"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return str(data.get("id", task_dir.name)), str(data.get("tier", "unknown"))


def discover_tasks(
    tasks_dir: Path = _DEFAULT_TASKS_DIR,
    *,
    tiers: Sequence[str] | None = None,
    task_ids: Sequence[str] | None = None,
) -> list[EvalTask]:
    """Discover and filter evaluation tasks containing task.json."""
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Tasks directory not found: {tasks_dir}")
    tier_filter = {t.strip().lower() for t in tiers if t.strip()} if tiers else None
    id_filter = {tid.strip() for tid in task_ids if tid.strip()} if task_ids else None
    if tier_filter and (unknown := tier_filter - _VALID_TIERS):
        raise ValueError(f"Unknown tier(s): {sorted(unknown)}")

    tasks: list[EvalTask] = []
    for entry in sorted(tasks_dir.iterdir()):
        meta_path = entry / "task.json"
        if not entry.is_dir() or not meta_path.is_file():
            continue
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        task_id = str(raw["id"])
        tier = str(raw["tier"]).lower()
        if tier not in _VALID_TIERS:
            raise ValueError(f"Task {task_id!r} has invalid tier {tier!r}")
        if tier_filter is not None and tier not in tier_filter:
            continue
        if id_filter is not None and task_id not in id_filter:
            continue
        tasks.append(
            EvalTask(
                id=task_id,
                tier=tier,
                title=str(raw["title"]),
                description=str(raw["description"]),
                path=entry.resolve(),
            )
        )
    tasks.sort(key=lambda item: (_TIER_ORDER[item.tier], item.id))
    return tasks


def _extract_traceback_source(box: Toolbox, traceback_text: str) -> tuple[str, str] | None:
    """Return (rel_path, content) for the deepest non-test .py file in the traceback."""
    selected: Path | None = None
    selected_rel: str | None = None
    for raw_candidate in _PY_PATH_RE.findall(traceback_text):
        candidate = raw_candidate.replace("\\", "/")
        try:
            resolved = resolve_repo_path(box.repo_root, candidate)
        except GuardrailError:
            continue
        if not resolved.is_file() or is_protected_test_path(box.repo_root, candidate, resolved):
            continue
        selected = resolved
        selected_rel = resolved.relative_to(box.repo_root).as_posix()
    if selected is None or selected_rel is None:
        return None
    snippet = box.read_file(selected_rel, max_lines=200)
    return selected_rel, snippet.content


def _copy_task_repo(task_dir: Path, tmp_root: Path) -> Path:
    dest = tmp_root / task_dir.name
    shutil.copytree(task_dir, dest, ignore=_COPY_IGNORE)
    return dest


def run_single_shot(
    task_dir: Path,
    llm: LLMClient,
    *,
    timeout_seconds: float = 15.0,
    max_output_chars: int = 8_000,
) -> TaskRunOutcome:
    """Run a single-turn LLM edit attempt on an isolated temporary copy of task_dir."""
    task_id, tier = _load_task_meta(task_dir)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"patchanvil-ss-{task_id}-") as tmp_dir:
        tmp_repo = _copy_task_repo(task_dir, Path(tmp_dir))
        box = Toolbox(
            tmp_repo,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
        )
        baseline = box.run_tests()
        if baseline.passed:
            return TaskRunOutcome(
                task_id, tier, SINGLE_SHOT_MODE, True, "already_passing",
                0, 0, 0, time.monotonic() - start,
            )

        files = "\n".join(box.list_files()) or "(no files)"
        parts = [
            f"Repository files:\n{files}",
            f"Baseline pytest failure (exit={baseline.exit_code}):\n{baseline.combined_output}",
        ]
        source_hit = _extract_traceback_source(box, baseline.combined_output)
        if source_hit is not None:
            rel_path, content = source_hit
            parts.append(f"Source file from traceback ({rel_path}):\n```python\n{content}\n```")

        messages = [
            Message("system", _SINGLE_SHOT_SYSTEM_PROMPT),
            Message("user", "\n\n".join(parts)),
        ]
        response = llm.generate(messages, [EDIT_FILE_TOOL_DEF])
        tokens = response.usage.effective_total
        blocked_edits = 0
        applied_any = False

        for call in response.tool_calls:
            if call.name != "edit_file" or not isinstance(call.arguments, dict):
                continue
            try:
                box.edit_file(**call.arguments)
                applied_any = True
            except GuardrailError:
                blocked_edits += 1
            except _NON_FATAL_EDIT_ERRORS:
                continue

        final = box.run_tests()
        if final.passed:
            status = "passed"
        elif blocked_edits > 0 and not applied_any:
            status = "blocked"
        else:
            status = "failed"
        return TaskRunOutcome(
            task_id, tier, SINGLE_SHOT_MODE, final.passed, status,
            1, tokens, blocked_edits, time.monotonic() - start,
        )


def run_agent_eval(
    task_dir: Path,
    llm_factory: Callable[[], LLMClient],
    *,
    config: AgentConfig | None = None,
) -> TaskRunOutcome:
    """Run BugFixerAgent on an isolated temporary copy of task_dir."""
    task_id, tier = _load_task_meta(task_dir)
    with tempfile.TemporaryDirectory(prefix=f"patchanvil-ag-{task_id}-") as tmp_dir:
        tmp_repo = _copy_task_repo(task_dir, Path(tmp_dir))
        result = BugFixerAgent(tmp_repo, llm_factory(), config).run()
        return TaskRunOutcome(
            task_id=task_id,
            tier=tier,
            mode=AGENT_MODE,
            passed=result.passed,
            status=result.trace.status,
            steps=result.trace.steps_used,
            tokens=result.trace.total_tokens,
            blocked_edits=result.trace.blocked_edits,
            duration_seconds=result.trace.duration_seconds,
        )


def run_benchmark(
    tasks: Sequence[EvalTask],
    llm_factory: Callable[[], LLMClient],
    *,
    max_steps: int = 8,
    max_tokens: int = 32_000,
    timeout_seconds: float = 15.0,
    delay_seconds: float = 0.0,
) -> BenchmarkReport:
    """Run both single-shot and agent evaluations across all given tasks."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")
    outcomes: list[TaskRunOutcome] = []
    model_name = "unknown"
    agent_cfg = AgentConfig(
        max_steps=max_steps,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        keep_changes=False,
    )
    for idx, task in enumerate(tasks):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        ss_llm = llm_factory()
        if idx == 0:
            model_name = ss_llm.model_name
        outcomes.append(run_single_shot(task.path, ss_llm, timeout_seconds=timeout_seconds))
        outcomes.append(run_agent_eval(task.path, llm_factory, config=agent_cfg))
    return BenchmarkReport(model=model_name, outcomes=outcomes)


def _format_rate(items: Sequence[TaskRunOutcome]) -> str:
    if not items:
        return "0/0 (0.0%)"
    passed = sum(1 for item in items if item.passed)
    return f"{passed}/{len(items)} ({(passed / len(items)) * 100:.1f}%)"


def format_markdown_report(report: BenchmarkReport) -> str:
    """Render Overall, By-Tier, and Per-Task comparison tables in Markdown."""
    ss_all = [o for o in report.outcomes if o.mode == SINGLE_SHOT_MODE]
    ag_all = [o for o in report.outcomes if o.mode == AGENT_MODE]

    def summary_row(label: str, items: Sequence[TaskRunOutcome]) -> str:
        avg_steps = (sum(o.steps for o in items) / len(items)) if items else 0.0
        avg_tokens = (sum(o.tokens for o in items) / len(items)) if items else 0.0
        blocked = sum(o.blocked_edits for o in items)
        return (
            f"| {label} | {_format_rate(items)} | {avg_steps:.1f} | {avg_tokens:.1f} | {blocked} |"
        )

    lines = [
        f"# patchanvil Benchmark Report (`{report.model}`)",
        "",
        "## Overall Comparison",
        "",
        "| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |",
        "| --- | --- | --- | --- | --- |",
        summary_row("Single-Shot LLM", ss_all),
        summary_row("Agent Loop", ag_all),
        "",
        "## Pass Rate by Tier",
        "",
        "| Tier | Single-Shot LLM | Agent Loop |",
        "| --- | --- | --- |",
    ]
    present_tiers = sorted(
        {o.tier for o in report.outcomes},
        key=lambda t: (_TIER_ORDER.get(t, 99), t),
    )
    for tier in present_tiers:
        ss_tier = [o for o in ss_all if o.tier == tier]
        ag_tier = [o for o in ag_all if o.tier == tier]
        lines.append(
            f"| {tier.title()} | {_format_rate(ss_tier)} | {_format_rate(ag_tier)} |"
        )

    lines.extend([
        "",
        "## Per-Task Breakdown",
        "",
        "| Task | Tier | Single-Shot LLM | Agent Loop | SS Tokens | Agent Steps "
        "| Agent Tokens | Blocked (SS/Agent) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    by_task: dict[str, dict[str, TaskRunOutcome]] = {}
    for outcome in report.outcomes:
        by_task.setdefault(outcome.task_id, {})[outcome.mode] = outcome
    task_order = sorted(
        by_task.items(),
        key=lambda pair: (
            _TIER_ORDER.get(next(iter(pair[1].values())).tier, 99),
            pair[0],
        ),
    )
    for task_id, modes in task_order:
        ss = modes.get(SINGLE_SHOT_MODE)
        ag = modes.get(AGENT_MODE)
        tier = (ss or ag).tier.title() if (ss or ag) else "Unknown"
        ss_status = f"{'PASS' if ss.passed else 'FAIL'} ({ss.status})" if ss else "-"
        ag_status = f"{'PASS' if ag.passed else 'FAIL'} ({ag.status})" if ag else "-"
        ss_tok = str(ss.tokens) if ss else "-"
        ag_steps = str(ag.steps) if ag else "-"
        ag_tok = str(ag.tokens) if ag else "-"
        blocked_pair = f"{ss.blocked_edits if ss else 0}/{ag.blocked_edits if ag else 0}"
        lines.append(
            f"| `{task_id}` | {tier} | {ss_status} | {ag_status} | {ss_tok} | "
            f"{ag_steps} | {ag_tok} | {blocked_pair} |"
        )
    return "\n".join(lines) + "\n"


def _build_mock_llm_factory(model_name: str) -> Callable[[], LLMClient]:
    def factory() -> LLMClient:
        def respond(
            messages: Sequence[Message], tools: Sequence[dict[str, Any]]
        ) -> LLMResponse:
            user_text = next((m.content for m in messages if m.role == "user"), "")
            is_pagination = "src/pagination.py" in user_text
            is_single_shot = len(tools) == 1
            if is_pagination and is_single_shot:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(
                            "edit_file",
                            {
                                "path": "tests/test_pagination.py",
                                "old_text": "== [1, 2]",
                                "new_text": "== [3, 4]",
                            },
                        ),
                    ),
                    usage=TokenUsage(120, 30, 150),
                )
            if is_pagination and not is_single_shot:
                tool_turns = sum(1 for m in messages if m.role == "tool")
                if tool_turns == 0:
                    return LLMResponse(
                        tool_calls=(ToolCall("read_file", {"path": "src/pagination.py"}),),
                        usage=TokenUsage(140, 20, 160),
                    )
                if tool_turns == 1:
                    return LLMResponse(
                        tool_calls=(
                            ToolCall(
                                "edit_file",
                                {
                                    "path": "src/pagination.py",
                                    "old_text": "start = page * page_size",
                                    "new_text": "start = (page - 1) * page_size",
                                },
                            ),
                        ),
                        usage=TokenUsage(180, 40, 220),
                    )
            return LLMResponse(
                text="Mock mode has no scripted patch for this task.",
                usage=TokenUsage(80, 10, 90),
            )

        return MockLLMClient(respond, model_name=model_name)

    return factory


def _split_filter_args(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    parts = [item.strip() for raw in values for item in raw.split(",") if item.strip()]
    return parts or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Single-Shot LLM edits vs BugFixerAgent on patchanvil eval tasks."
    )
    parser.add_argument(
        "--provider", choices=("gemini", "openrouter", "ollama", "mock"), default="gemini"
    )
    parser.add_argument("--model", default=None, help="Model override (uses provider default).")
    parser.add_argument("--base-url", default=None, help="Endpoint override for openrouter/ollama.")
    parser.add_argument(
        "--tier",
        action="append",
        help="Filter by tier (easy, medium, hard); repeatable or comma-separated.",
    )
    parser.add_argument(
        "--task",
        action="append",
        help="Filter by specific task id; repeatable or comma-separated.",
    )
    parser.add_argument("--tasks-dir", type=Path, default=_DEFAULT_TASKS_DIR)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32_000)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to sleep between tasks (helpful for free-tier RPM pacing).",
    )
    parser.add_argument("--output", type=Path, help="Write Markdown report to this file.")
    parser.add_argument("--json-output", type=Path, help="Write raw JSON report to this file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.delay < 0:
        print("Error: --delay must be non-negative.", file=sys.stderr)
        return 2
    tasks = discover_tasks(
        args.tasks_dir,
        tiers=_split_filter_args(args.tier),
        task_ids=_split_filter_args(args.task),
    )
    if not tasks:
        print("No matching eval tasks found.", file=sys.stderr)
        return 1

    try:
        if args.provider == "mock":
            llm_factory = _build_mock_llm_factory(args.model or "mock-demo")
        else:
            # Validate client construction eagerly before running any tasks.
            create_llm_client(
                args.provider,
                model=args.model,
                base_url=args.base_url,
                timeout_seconds=max(args.timeout, 30.0),
            )

            def llm_factory() -> LLMClient:
                return create_llm_client(
                    args.provider,
                    model=args.model,
                    base_url=args.base_url,
                    timeout_seconds=max(args.timeout, 30.0),
                )

        report = run_benchmark(
            tasks,
            llm_factory,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout,
            delay_seconds=args.delay,
        )
    except (LLMError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    markdown = format_markdown_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(report.to_json() + "\n", encoding="utf-8")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
