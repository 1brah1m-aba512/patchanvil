"""Deterministic end-to-end tests for BugFixerAgent using MockLLMClient."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchanvil.agent import AgentConfig, BugFixerAgent, compute_auto_token_budget
from patchanvil.llm import LLMError, LLMResponse, MockLLMClient, TokenUsage, ToolCall


def _make_repo(tmp_path: Path, *, buggy: bool = True) -> tuple[Path, Path, Path]:
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    calc = src_dir / "calc.py"
    calc.write_text(
        "def add(a: int, b: int) -> int:\n"
        + ("    return a - b\n" if buggy else "    return a + b\n"),
        encoding="utf-8",
    )
    test_file = tests_dir / "test_calc.py"
    test_file.write_text(
        "from src.calc import add\n\n"
        "def test_add() -> None:\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_add_zero() -> None:\n"
        "    assert add(4, 0) == 4\n",
        encoding="utf-8",
    )
    return tmp_path, calc, test_file


def test_agent_already_passing_makes_zero_llm_calls(tmp_path: Path) -> None:
    repo, _, _ = _make_repo(tmp_path, buggy=False)
    llm = MockLLMClient([])
    result = BugFixerAgent(repo, llm).run()
    assert result.passed is True
    assert result.status == "already_passing"
    assert result.applied is False
    assert result.patch_diff == ""
    assert result.trace.steps_used == 0
    assert llm.history == []


def test_agent_happy_path_multi_step(tmp_path: Path) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(ToolCall("list_files", {}),),
                usage=TokenUsage(total_tokens=20),
            ),
            LLMResponse(
                tool_calls=(ToolCall("read_file", {"path": "src/calc.py"}),),
                usage=TokenUsage(total_tokens=30),
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                ),
                usage=TokenUsage(total_tokens=40),
            ),
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(max_steps=6)).run()
    assert result.passed is True
    assert result.status == "passed"
    assert result.applied is True
    assert "return a + b" in calc.read_text(encoding="utf-8")
    assert "-    return a - b" in result.patch_diff
    assert "+    return a + b" in result.patch_diff
    assert result.trace.steps_used == 3
    assert result.trace.total_tokens == 90
    assert result.trace.blocked_edits == 0
    assert any(s.action == "auto_verify" and s.outcome == "passed" for s in result.trace.steps)


def test_agent_dry_run_rolls_back_after_verified_pass(tmp_path: Path) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    original = calc.read_text(encoding="utf-8")
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                )
            )
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(keep_changes=False)).run()
    assert result.passed is True
    assert result.status == "passed"
    assert result.applied is False
    assert "+    return a + b" in result.patch_diff
    assert calc.read_text(encoding="utf-8") == original
    assert any(s.action == "rollback" and s.outcome == "rolled_back" for s in result.trace.steps)


def test_agent_blocks_test_file_edit_then_recovers(tmp_path: Path) -> None:
    repo, calc, test_file = _make_repo(tmp_path)
    original_test = test_file.read_text(encoding="utf-8")
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "tests/test_calc.py",
                            "old_text": "assert add(2, 3) == 5",
                            "new_text": "assert True",
                        },
                    ),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                )
            ),
        ]
    )
    result = BugFixerAgent(repo, llm).run()
    assert result.passed is True
    assert result.trace.blocked_edits == 1
    assert test_file.read_text(encoding="utf-8") == original_test
    assert "return a + b" in calc.read_text(encoding="utf-8")
    assert any("BLOCKED (TestFileProtectedError)" in m.content for m in llm.history[1])


def test_agent_blocks_syntax_error_then_recovers(tmp_path: Path) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return (a + b",
                        },
                    ),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                )
            ),
        ]
    )
    result = BugFixerAgent(repo, llm).run()
    assert result.passed is True
    assert result.trace.blocked_edits == 1
    assert "return a + b" in calc.read_text(encoding="utf-8")
    assert any("BLOCKED (SyntaxValidationError)" in m.content for m in llm.history[1])


def test_agent_step_budget_exhaustion_rolls_back_and_keeps_candidate_diff(tmp_path: Path) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    original = calc.read_text(encoding="utf-8")
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a * b",
                        },
                    ),
                )
            ),
            LLMResponse(tool_calls=(ToolCall("list_files", {}),)),
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(max_steps=2)).run()
    assert result.passed is False
    assert result.status == "budget_exhausted"
    assert result.applied is False
    assert calc.read_text(encoding="utf-8") == original
    assert "+    return a * b" in result.patch_diff
    assert any(s.action == "rollback" for s in result.trace.steps)


def test_agent_token_budget_exhaustion_rolls_back(tmp_path: Path) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    original = calc.read_text(encoding="utf-8")
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a * b",
                        },
                    ),
                ),
                usage=TokenUsage(total_tokens=100),
            ),
            LLMResponse(tool_calls=(ToolCall("list_files", {}),)),
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(max_steps=5, max_tokens=50)).run()
    assert result.passed is False
    assert result.status == "token_budget_exhausted"
    assert result.applied is False
    assert result.trace.steps_used == 1
    assert calc.read_text(encoding="utf-8") == original
    assert "+    return a * b" in result.patch_diff


def test_agent_ignores_narrowed_run_tests_and_handles_nudge_and_unknown_tool(
    tmp_path: Path,
) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    llm = MockLLMClient(
        [
            LLMResponse(text="Let me think about this."),
            LLMResponse(tool_calls=(ToolCall("no_such_tool", {}),)),
            LLMResponse(
                tool_calls=(
                    ToolCall("run_tests", {"test_target": "tests/test_calc.py::test_add_zero"}),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                )
            ),
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(max_steps=5)).run()
    assert result.passed is True
    assert result.trace.steps_used == 4
    assert "return a + b" in calc.read_text(encoding="utf-8")
    assert any(s.action == "assistant_message" for s in result.trace.steps)
    assert any(s.outcome == "error" and s.tool_name == "no_such_tool" for s in result.trace.steps)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_steps": 0},
        {"max_steps": True},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": -1.0},
        {"timeout_seconds": True},
        {"max_output_chars": -1},
        {"max_output_chars": False},
    ],
)
def test_agent_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("keep_changes", [True, False])
def test_agent_rolls_back_dirty_edits_on_llm_error(tmp_path: Path, keep_changes: bool) -> None:
    repo, calc, _ = _make_repo(tmp_path)
    original = calc.read_text(encoding="utf-8")

    def boom(messages: object, tools: object) -> LLMResponse:
        if len(llm.history) == 1:
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a * b",
                        },
                    ),
                )
            )
        raise LLMError("provider crashed")

    llm = MockLLMClient(boom)
    with pytest.raises(LLMError, match="provider crashed"):
        BugFixerAgent(repo, llm, AgentConfig(max_steps=4, keep_changes=keep_changes)).run()
    assert calc.read_text(encoding="utf-8") == original


def test_agent_clamps_run_tests_timeout_and_canonical_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from patchanvil import tools as tools_mod

    seen_timeouts: list[float] = []
    real_run_pytest = tools_mod.run_pytest

    def spy_run_pytest(*args: object, **kwargs: object) -> object:
        seen_timeouts.append(float(kwargs["timeout_seconds"]))  # type: ignore[arg-type]
        return real_run_pytest(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tools_mod, "run_pytest", spy_run_pytest)
    repo, _, _ = _make_repo(tmp_path)
    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall("run_tests", {"timeout_seconds": float("nan")}),
                    ToolCall("run_tests", {"timeout_seconds": 9999}),
                )
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall("run_tests", {"test_target": "./tests/test_calc.py::test_add_zero"}),
                )
            ),
        ]
    )
    result = BugFixerAgent(
        repo,
        llm,
        AgentConfig(max_steps=2, timeout_seconds=5.0, test_target="tests/test_calc.py::test_add"),
    ).run()
    assert result.passed is False
    assert seen_timeouts == [5.0, 5.0, 5.0]
    assert any("ERROR (ValueError)" in m.content for m in llm.history[1])


def test_agent_empty_diff_victory_guard(tmp_path: Path) -> None:
    repo, _, _ = _make_repo(tmp_path)
    confirm_called = False

    def confirm(diff: str) -> bool:
        nonlocal confirm_called
        confirm_called = True
        return True

    # Pass a test_target that fails baseline, then let run_tests pass via flaky-style fix?
    # Simpler: monkeypatch Toolbox.run_tests to fail baseline then pass without editing.
    from patchanvil.sandbox import TestResult
    from patchanvil.tools import Toolbox

    calls = 0
    real_run = Toolbox.run_tests

    def flaky(
        self: Toolbox, test_target: str | None = None, *, timeout_seconds: float | None = None
    ) -> TestResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_run(self, test_target, timeout_seconds=timeout_seconds)
        return TestResult(True, 0, "1 passed", "", False, False, 0.01, ("pytest",))

    llm = MockLLMClient([LLMResponse(tool_calls=(ToolCall("run_tests", {}),))])
    mp = pytest.MonkeyPatch()
    mp.setattr(Toolbox, "run_tests", flaky)
    try:
        res = BugFixerAgent(repo, llm).run(confirm_apply=confirm)
    finally:
        mp.undo()

    assert res.passed is True
    assert res.applied is False
    assert res.patch_diff == ""
    assert confirm_called is False


def test_compute_auto_token_budget_scaling_and_clamps() -> None:
    assert compute_auto_token_budget(500, 500, 4) == 32_000
    assert compute_auto_token_budget(12_000, 1_200, 8) == 60_000
    assert compute_auto_token_budget(100_000, 2_000, 12) == 128_000


def test_agent_config_auto_max_tokens_and_run_sizing(tmp_path: Path) -> None:
    assert AgentConfig().max_tokens is None
    assert AgentConfig(max_tokens=None).max_tokens is None

    repo, calc, _ = _make_repo(tmp_path)
    # Create enough files that prompt_chars scales auto budget above 32_000.
    filler_dir = repo / "src" / "pkg"
    filler_dir.mkdir()
    for i in range(400):
        (filler_dir / f"module_with_descriptive_name_{i:03d}.py").write_text("", encoding="utf-8")

    llm = MockLLMClient(
        [
            LLMResponse(
                tool_calls=(ToolCall("list_files", {}),),
                usage=TokenUsage(total_tokens=35_000),
            ),
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                ),
                usage=TokenUsage(total_tokens=1_000),
            ),
        ]
    )
    result = BugFixerAgent(repo, llm, AgentConfig(max_steps=8, max_tokens=None)).run()
    assert result.passed is True
    assert result.trace.steps_used == 2
    assert result.trace.total_tokens == 36_000
    assert "return a + b" in calc.read_text(encoding="utf-8")
