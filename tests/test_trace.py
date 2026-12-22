"""Unit tests for patchanvil.trace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from patchanvil.trace import RunTrace, TraceStep


def _sample_trace(
    patch_diff: str = "--- a/src/calc.py\n+++ b/src/calc.py\n-return a - b\n+return a + b\n",
) -> RunTrace:
    return RunTrace(
        repo_root="/tmp/demo",
        model="mock-llm",
        status="passed",
        started_at="2026-12-22T14:00:00+00:00",
        duration_seconds=1.25,
        steps_used=2,
        max_steps=8,
        total_tokens=150,
        blocked_edits=1,
        applied=True,
        patch_diff=patch_diff,
        steps=[
            TraceStep(
                0, "baseline_test", "failed", "Baseline pytest failed (exit=1)",
                duration_seconds=0.3,
            ),
            TraceStep(
                1,
                "tool_call",
                "blocked",
                "Editing protected test file is forbidden",
                tool_name="edit_file",
                arguments={"path": "tests/test_calc.py"},
                duration_seconds=0.01,
                tokens=70,
            ),
            TraceStep(
                2,
                "auto_verify",
                "passed",
                "Auto-verify pytest passed (exit=0)",
                duration_seconds=0.4,
            ),
        ],
    )


def test_run_trace_json_round_trip() -> None:
    trace = _sample_trace()
    parsed = json.loads(trace.to_json())
    assert parsed["status"] == "passed"
    assert parsed["model"] == "mock-llm"
    assert parsed["blocked_edits"] == 1
    assert parsed["total_tokens"] == 150
    assert parsed["applied"] is True
    assert len(parsed["steps"]) == 3
    assert parsed["steps"][1]["tool_name"] == "edit_file"
    assert parsed["steps"][1]["outcome"] == "blocked"


def test_run_trace_markdown_contains_summary_steps_and_diff() -> None:
    md = _sample_trace().to_markdown()
    assert "| Status | `passed` |" in md
    assert "| Model | `mock-llm` |" in md
    assert "| Steps | 2/8 |" in md
    assert "| Tokens | 150 |" in md
    assert "| Blocked Edits | 1 |" in md
    assert "| Applied | True |" in md
    assert "`tool_call (edit_file)` | **blocked**" in md
    assert "```diff" in md
    assert "+return a + b" in md


def test_run_trace_markdown_no_diff_and_write(tmp_path: Path) -> None:
    trace = _sample_trace(patch_diff="")
    assert "## Patch Diff" not in trace.to_markdown()

    out_dir = tmp_path / "traces"
    json_path, md_path = trace.write(out_dir, run_id="demo-run-1")
    assert json_path == out_dir / "demo-run-1.json"
    assert md_path == out_dir / "demo-run-1.md"
    assert json.loads(json_path.read_text(encoding="utf-8"))["status"] == "passed"
    assert "# patchanvil Run Trace" in md_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid run_id"):
        trace.write(out_dir, run_id="../escape")


def test_run_trace_unique_ids_private_perms_and_scoped_gitignore(tmp_path: Path) -> None:
    import os
    import stat

    trace = _sample_trace()
    pa_dir = tmp_path / "repo" / ".patchanvil" / "traces"
    j1, m1 = trace.write(pa_dir)
    j2, m2 = trace.write(pa_dir)
    assert j1 != j2 and m1 != m2
    assert (pa_dir.parent / ".gitignore").read_text(encoding="utf-8") == "*\n"

    if os.name == "posix":
        assert stat.S_IMODE(j1.stat().st_mode) == 0o600
        assert stat.S_IMODE(m1.stat().st_mode) == 0o600
        j1.chmod(0o644)
        trace.write(pa_dir, run_id=j1.stem)
        assert stat.S_IMODE(j1.stat().st_mode) == 0o600

    # Custom trace dir must not touch parent .gitignore
    custom_dir = tmp_path / "custom" / "traces"
    trace.write(custom_dir, run_id="custom-1")
    assert not (custom_dir / ".gitignore").exists()
    assert not (custom_dir.parent / ".gitignore").exists()

    # Writing directly inside .patchanvil writes .patchanvil/.gitignore
    direct_pa = tmp_path / "other" / ".patchanvil"
    trace.write(direct_pa, run_id="direct-1")
    assert (direct_pa / ".gitignore").read_text(encoding="utf-8") == "*\n"
