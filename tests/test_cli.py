"""Offline unit and integration tests for patchanvil.cli."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from patchanvil import cli
from patchanvil.agent import AgentConfig, BugFixerAgent
from patchanvil.llm import LLMError, LLMResponse, MockLLMClient, TokenUsage, ToolCall


def _make_failing_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_ops.py").write_text(
        "from src.math_ops import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return repo


def _fix_llm() -> MockLLMClient:
    return MockLLMClient(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/math_ops.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                        call_id="c1",
                    ),
                ),
                usage=TokenUsage(100, 20, 120),
            )
        ],
        model_name="mock-cli",
    )


def _failing_llm() -> MockLLMClient:
    return MockLLMClient(
        [LLMResponse(text="not sure", usage=TokenUsage(10, 5, 15))],
        model_name="mock-fail",
    )


def test_agent_confirm_apply_hook(tmp_path: Path) -> None:
    repo = _make_failing_repo(tmp_path)
    original = (repo / "src" / "math_ops.py").read_text(encoding="utf-8")
    seen_diffs: list[str] = []

    def decline(diff: str) -> bool:
        seen_diffs.append(diff)
        return False

    res = BugFixerAgent(repo, _fix_llm(), AgentConfig(max_steps=3)).run(confirm_apply=decline)
    assert res.passed is True
    assert res.applied is False
    assert seen_diffs and "return a + b" in seen_diffs[0]
    assert (repo / "src" / "math_ops.py").read_text(encoding="utf-8") == original
    assert any("User declined patch" in s.summary for s in res.trace.steps)

    dry_called = False

    def should_not_call(diff: str) -> bool:
        nonlocal dry_called
        dry_called = True
        return True

    dry_res = BugFixerAgent(
        repo, _fix_llm(), AgentConfig(max_steps=3, keep_changes=False)
    ).run(confirm_apply=should_not_call)
    assert dry_res.passed is True
    assert dry_res.applied is False
    assert dry_called is False
    assert any("Dry-run rollback" in s.summary for s in dry_res.trace.steps)


def test_cli_fix_yes_keeps_edits_and_writes_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())

    code = cli.main(["fix", str(repo), "--yes"])
    out = capsys.readouterr().out

    assert code == 0
    assert "return a + b" in (repo / "src" / "math_ops.py").read_text(encoding="utf-8")
    assert "Changes: applied" in out
    assert "Patch diff:" in out
    traces_dir = repo / ".patchanvil" / "traces"
    json_files = list(traces_dir.glob("*.json"))
    md_files = list(traces_dir.glob("*.md"))
    assert len(json_files) == 1 and len(md_files) == 1


def test_cli_fix_dry_run_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    original = (repo / "src" / "math_ops.py").read_text(encoding="utf-8")
    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())

    code = cli.main(["fix", str(repo), "--dry-run", "--no-trace"])
    out = capsys.readouterr().out

    assert code == 0
    assert (repo / "src" / "math_ops.py").read_text(encoding="utf-8") == original
    assert "Changes: rolled back" in out
    assert "return a + b" in out
    assert not (repo / ".patchanvil").exists()


def test_cli_fix_interactive_yes_and_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_yes = _make_failing_repo(tmp_path / "yes")
    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "y")

    assert cli.main(["fix", str(repo_yes), "--no-trace"]) == 0
    assert "return a + b" in (repo_yes / "src" / "math_ops.py").read_text(encoding="utf-8")
    assert "Verified patch diff:" in capsys.readouterr().out

    repo_no = _make_failing_repo(tmp_path / "no")
    original = (repo_no / "src" / "math_ops.py").read_text(encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _: "n")

    assert cli.main(["fix", str(repo_no), "--no-trace"]) == 0
    assert (repo_no / "src" / "math_ops.py").read_text(encoding="utf-8") == original
    assert "Changes: rolled back" in capsys.readouterr().out


def test_cli_fix_failure_and_llm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    original = (repo / "src" / "math_ops.py").read_text(encoding="utf-8")
    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _failing_llm())

    assert cli.main(["fix", str(repo), "--max-steps", "1", "--no-trace"]) == 1
    assert (repo / "src" / "math_ops.py").read_text(encoding="utf-8") == original

    def raise_missing(*args: object, **kwargs: object) -> object:
        raise LLMError("Missing Gemini API key")

    monkeypatch.setattr(cli, "create_llm_client", raise_missing)
    code = cli.main(["fix", str(repo), "--no-trace"])
    err = capsys.readouterr().err
    assert code == 2
    assert "Missing Gemini API key" in err

    missing_repo = tmp_path / "does-not-exist"
    assert cli.main(["fix", str(missing_repo)]) == 2


def test_cli_trace_directory_and_file_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    trace_dir = tmp_path / "traces"
    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())
    assert cli.main(["fix", str(repo), "--yes", "--trace-dir", str(trace_dir)]) == 0
    capsys.readouterr()

    first_json = next(trace_dir.glob("*.json"))
    older = json.loads(first_json.read_text(encoding="utf-8"))
    older["status"] = "budget_exhausted"
    older["model"] = "older-model"
    second_json = trace_dir / "older.json"
    second_json.write_text(json.dumps(older, indent=2), encoding="utf-8")
    os.utime(second_json, (first_json.stat().st_atime - 60, first_json.stat().st_mtime - 60))

    assert cli.main(["trace", str(trace_dir)]) == 0
    listing = capsys.readouterr().out.splitlines()
    assert listing[0] == "STATUS | MODEL | STEPS | TOKENS | PATH"
    assert "mock-cli" in listing[1]
    assert "older-model" in listing[2]

    assert cli.main(["trace", str(first_json)]) == 0
    md_out = capsys.readouterr().out
    assert "# patchanvil Run Trace" in md_out

    assert cli.main(["trace", str(first_json), "--diff-only"]) == 0
    diff_out = capsys.readouterr().out
    assert "--- a/src/math_ops.py" in diff_out
    assert "+    return a + b" in diff_out

    assert cli.main(["trace", str(first_json), "--raw"]) == 0
    raw_out = capsys.readouterr().out
    assert json.loads(raw_out)["model"] == "mock-cli"

    bad_json = trace_dir / "bad.json"
    bad_json.write_text("{}", encoding="utf-8")
    assert cli.main(["trace", str(bad_json)]) == 1
    assert cli.main(["trace", str(tmp_path / "missing.json")]) == 1


def test_cli_eval_mock_and_console_script(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["eval", "--provider", "mock", "--task", "easy_01_off_by_one"]) == 0
    out = capsys.readouterr().out
    assert "## Overall Comparison" in out
    assert "easy_01_off_by_one" in out

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        ["uv", "run", "patchanvil", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fix" in proc.stdout and "eval" in proc.stdout and "trace" in proc.stdout


def test_cli_hardening_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["fix", str(repo), "--dry-run", "--yes"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    for bad_timeout in ("nan", "inf", "-1", "0"):
        assert cli.main(["fix", str(repo), "--timeout", bad_timeout, "--no-trace"]) == 2
    capsys.readouterr()

    assert cli._is_num(float("nan")) is False
    assert cli._is_num(float("inf")) is False
    assert cli._is_num(True) is False
    assert cli._is_num(1.5) is True

    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())

    def raise_os_error(self: object, output_dir: Path, run_id: str | None = None) -> tuple:
        raise OSError("read-only fs")

    monkeypatch.setattr(cli.RunTrace, "write", raise_os_error)
    assert cli.main(["fix", str(repo), "--yes"]) == 2
    assert "read-only fs" in capsys.readouterr().err

    sys_path_before = list(sys.path)
    mod = cli._load_eval_benchmark()
    assert hasattr(mod, "main")
    assert sys.path == sys_path_before


def test_cli_fix_max_tokens_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_failing_repo(tmp_path)
    seen_configs: list[AgentConfig] = []
    real_agent = cli.BugFixerAgent

    def spy_agent(repo_root: Path, llm: object, cfg: AgentConfig | None = None) -> BugFixerAgent:
        assert cfg is not None
        seen_configs.append(cfg)
        return real_agent(repo_root, llm, cfg)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "create_llm_client", lambda *a, **kw: _fix_llm())
    monkeypatch.setattr(cli, "BugFixerAgent", spy_agent)

    assert cli.main(["fix", str(repo), "--yes", "--no-trace", "--max-tokens", "auto"]) == 0
    assert seen_configs[-1].max_tokens is None

    repo2 = _make_failing_repo(tmp_path / "r2")
    assert cli.main(["fix", str(repo2), "--yes", "--no-trace", "--max-tokens", "50000"]) == 0
    assert seen_configs[-1].max_tokens == 50_000
    capsys.readouterr()

    for bad_tokens in ("0", "-10", "nope"):
        assert (
            cli.main(["fix", str(repo2), "--no-trace", "--max-tokens", bad_tokens]) == 2
        )
        assert "max_tokens" in capsys.readouterr().err
