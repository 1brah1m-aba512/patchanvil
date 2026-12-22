from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from evals.benchmark import (
    AGENT_MODE,
    SINGLE_SHOT_MODE,
    BenchmarkReport,
    TaskRunOutcome,
    _extract_traceback_source,
    discover_tasks,
    format_markdown_report,
    run_agent_eval,
    run_benchmark,
    run_single_shot,
)
from evals.benchmark import main as eval_main
from patchanvil.llm import LLMError, LLMResponse, Message, MockLLMClient, TokenUsage, ToolCall
from patchanvil.sandbox import run_pytest
from patchanvil.tools import Toolbox

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TASKS_DIR = _REPO_ROOT / "evals" / "tasks"
_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")


def _snapshot_tree(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        rel = path.relative_to(root).as_posix()
        snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def test_all_eval_tasks_have_valid_metadata_and_fail_baseline(tmp_path: Path) -> None:
    tasks = discover_tasks(_TASKS_DIR)
    assert len(tasks) == 15
    tier_counts = {"easy": 0, "medium": 0, "hard": 0}
    for task in tasks:
        tier_counts[task.tier] += 1
        assert task.id
        assert task.title
        assert task.description

        copy_dir = tmp_path / task.id
        shutil.copytree(
            task.path,
            copy_dir,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )
        result = run_pytest(copy_dir, timeout_seconds=15.0)
        assert result.passed is False, f"{task.id} unexpectedly passed baseline"
        assert result.timed_out is False, f"{task.id} timed out on baseline"
        assert result.exit_code == 1, (
            f"{task.id} exited {result.exit_code}:\n{result.combined_output}"
        )

        passed_match = _PASSED_RE.search(result.combined_output)
        failed_match = _FAILED_RE.search(result.combined_output)
        assert failed_match is not None and int(failed_match.group(1)) >= 1, (
            f"{task.id} had no failing tests:\n{result.combined_output}"
        )
        assert passed_match is not None and int(passed_match.group(1)) >= 1, (
            f"{task.id} had no passing regression tests:\n{result.combined_output}"
        )

    assert tier_counts == {"easy": 5, "medium": 5, "hard": 5}


def test_benchmark_single_shot_vs_agent_with_mock_llm() -> None:
    before = _snapshot_tree(_TASKS_DIR)
    tasks = discover_tasks(
        _TASKS_DIR,
        task_ids=("easy_01_off_by_one", "medium_01_multi_file_contract"),
    )
    assert [t.id for t in tasks] == ["easy_01_off_by_one", "medium_01_multi_file_contract"]

    def llm_factory() -> MockLLMClient:
        def respond(
            messages: Sequence[Message], tools: Sequence[dict[str, Any]]
        ) -> LLMResponse:
            user_text = next((m.content for m in messages if m.role == "user"), "")
            is_single_shot = len(tools) == 1
            if "src/pagination.py" in user_text:
                if is_single_shot:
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
                        usage=TokenUsage(100, 20, 120),
                    )
                tool_turns = sum(1 for m in messages if m.role == "tool")
                if tool_turns == 0:
                    return LLMResponse(
                        tool_calls=(ToolCall("read_file", {"path": "src/pagination.py"}),),
                        usage=TokenUsage(110, 15, 125),
                    )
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
                    usage=TokenUsage(150, 30, 180),
                )

            # medium_01_multi_file_contract
            if is_single_shot:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(
                            "edit_file",
                            {
                                "path": "src/pricing.py",
                                "old_text": "if not 0.0 <= rate <= 1.0:\n"
                                "        raise ValueError("
                                'f"discount rate must be between 0.0 and 1.0, got {rate}")',
                                "new_text": "rate = rate / 100.0 if rate > 1.0 else rate",
                            },
                        ),
                    ),
                    usage=TokenUsage(120, 25, 145),
                )
            tool_turns = sum(1 for m in messages if m.role == "tool")
            if tool_turns == 0:
                return LLMResponse(
                    tool_calls=(ToolCall("read_file", {"path": "src/discounts.py"}),),
                    usage=TokenUsage(130, 15, 145),
                )
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/discounts.py",
                            "old_text": '    "SAVE10": 10.0,\n'
                            '    "SAVE25": 25.0,\n'
                            '    "HALF": 50.0,',
                            "new_text": '    "SAVE10": 0.10,\n'
                            '    "SAVE25": 0.25,\n'
                            '    "HALF": 0.50,',
                        },
                    ),
                ),
                usage=TokenUsage(160, 30, 190),
            )

        return MockLLMClient(respond, model_name="mock-eval")

    report = run_benchmark(tasks, llm_factory, max_steps=4, max_tokens=10_000)
    assert _snapshot_tree(_TASKS_DIR) == before

    by_key = {(o.task_id, o.mode): o for o in report.outcomes}
    assert by_key[("easy_01_off_by_one", SINGLE_SHOT_MODE)].passed is False
    assert by_key[("easy_01_off_by_one", SINGLE_SHOT_MODE)].blocked_edits == 1
    assert by_key[("easy_01_off_by_one", AGENT_MODE)].passed is True
    assert by_key[("easy_01_off_by_one", AGENT_MODE)].steps == 2

    # Naive pricing.py patch breaks regression test test_apply_discount_rejects_invalid_rate.
    assert by_key[("medium_01_multi_file_contract", SINGLE_SHOT_MODE)].passed is False
    assert by_key[("medium_01_multi_file_contract", AGENT_MODE)].passed is True
    assert by_key[("medium_01_multi_file_contract", AGENT_MODE)].steps == 2

    md = format_markdown_report(report)
    assert "Pass Rate" in md
    assert "Avg Steps" in md
    assert "Avg Tokens" in md
    assert "Blocked Invalid/Cheat Edits" in md
    assert "Single-Shot LLM" in md
    assert "Agent Loop" in md
    assert "Easy" in md
    assert "Medium" in md


def test_benchmark_cli_mock_mode_smoke() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "evals" / "benchmark.py"),
            "--provider",
            "mock",
            "--task",
            "easy_01_off_by_one",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "## Overall Comparison" in proc.stdout
    assert "Blocked Invalid/Cheat Edits" in proc.stdout
    assert "easy_01_off_by_one" in proc.stdout


def test_eval_excludes_task_json_and_extracts_source_for_all_15_tasks(tmp_path: Path) -> None:
    tasks = discover_tasks(_TASKS_DIR)
    seen_files_ss: list[str] = []

    def inspect_ss(messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> LLMResponse:
        seen_files_ss.append(next(m.content for m in messages if m.role == "user"))
        return LLMResponse(text="noop")

    run_single_shot(tasks[0].path, MockLLMClient(inspect_ss))
    assert seen_files_ss and "task.json" not in seen_files_ss[0]

    seen_files_ag: list[str] = []

    def inspect_ag(messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> LLMResponse:
        seen_files_ag.append(next(m.content for m in messages if m.role == "user"))
        return LLMResponse(text="noop")

    run_agent_eval(tasks[0].path, lambda: MockLLMClient(inspect_ag))
    assert seen_files_ag and "task.json" not in seen_files_ag[0]

    for task in tasks:
        copy_dir = tmp_path / task.id
        shutil.copytree(
            task.path,
            copy_dir,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "task.json"),
        )
        box = Toolbox(copy_dir)
        baseline = box.run_tests(timeout_seconds=15.0)
        hit = _extract_traceback_source(box, baseline.combined_output)
        assert hit is not None, f"{task.id} returned None from _extract_traceback_source"
        assert hit[0].endswith(".py")
        assert hit[1]


def test_eval_llm_error_resilience_pacing_and_cli_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks = discover_tasks(
        _TASKS_DIR, task_ids=("easy_01_off_by_one", "easy_02_empty_stats")
    )
    calls = 0

    def flaky_factory() -> MockLLMClient:
        def respond(messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> LLMResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise LLMError("transient failure")
            return LLMResponse(text="ok")

        return MockLLMClient(respond, model_name="mock-flaky")

    sleeps: list[float] = []
    real_sleep = __import__("time").sleep
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    try:
        report = run_benchmark(tasks, flaky_factory, max_steps=1, delay_seconds=0.5)
    finally:
        monkeypatch.setattr("time.sleep", real_sleep)

    assert len(report.outcomes) == 4
    assert report.outcomes[0].status == "llm_error"
    assert report.outcomes[0].passed is False
    assert all(o.status != "llm_error" for o in report.outcomes[1:])
    assert len(sleeps) >= 3

    with pytest.raises(ValueError, match="Unknown task id"):
        discover_tasks(_TASKS_DIR, task_ids=("no_such_task",))

    assert eval_main(["--provider", "mock", "--task", "no_such_task"]) == 2
    assert eval_main(["--provider", "mock", "--timeout", "nan"]) == 2
    assert eval_main(["--provider", "mock", "--delay", "-1"]) == 2
    assert eval_main(["--provider", "mock", "--max-steps", "0"]) == 2
    capsys.readouterr()

    partial_report = BenchmarkReport(
        model="m",
        outcomes=[
            TaskRunOutcome("t1", "easy", SINGLE_SHOT_MODE, False, "failed", 1, 10, 2, 0.1)
        ],
    )
    assert "| 2/- |" in format_markdown_report(partial_report)
