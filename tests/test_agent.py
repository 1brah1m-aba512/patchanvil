"""Deterministic end-to-end tests for BugFixerAgent using MockLLMClient."""

from __future__ import annotations

from pathlib import Path

from patchanvil.agent import AgentConfig, BugFixerAgent
from patchanvil.llm import LLMResponse, MockLLMClient, TokenUsage, ToolCall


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
