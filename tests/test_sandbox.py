"""Unit tests for patchanvil.sandbox."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from patchanvil.sandbox import run_pytest, truncate_output


def test_truncate_output_short_text_unchanged() -> None:
    text, truncated = truncate_output("hello world", max_chars=50)
    assert text == "hello world"
    assert truncated is False


def test_truncate_output_preserves_head_and_tail_within_cap() -> None:
    raw = "H" * 200 + "M" * 600 + "T" * 200
    text, truncated = truncate_output(raw, max_chars=200)
    assert truncated is True
    assert len(text) <= 200
    assert text.startswith("H")
    assert text.endswith("T")
    assert "... [truncated " in text


def test_truncate_output_tiny_max_chars() -> None:
    raw = "abcdefghijklmnopqrstuvwxyz" * 5
    text, truncated = truncate_output(raw, max_chars=10)
    assert truncated is True
    assert len(text) <= 10

    empty, empty_truncated = truncate_output(raw, max_chars=0)
    assert empty == ""
    assert empty_truncated is True


def test_run_pytest_passing(tmp_path: Path) -> None:
    (tmp_path / "test_ok.py").write_text(
        "def test_add():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    result = run_pytest(tmp_path)
    assert result.passed is True
    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.truncated is False
    assert "1 passed" in result.combined_output


def test_run_pytest_failing_includes_traceback(tmp_path: Path) -> None:
    (tmp_path / "test_fail.py").write_text(
        "def test_broken():\n    assert 1 + 1 == 3\n",
        encoding="utf-8",
    )
    result = run_pytest(tmp_path)
    assert result.passed is False
    assert result.exit_code == 1
    assert result.timed_out is False
    assert "AssertionError" in result.combined_output or "assert (1 + 1) == 3" in result.stdout


def test_run_pytest_timeout_kills_process(tmp_path: Path) -> None:
    (tmp_path / "test_slow.py").write_text(
        "import time\n\ndef test_hang():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    start = time.monotonic()
    result = run_pytest(tmp_path, timeout_seconds=0.5)
    elapsed = time.monotonic() - start
    assert result.passed is False
    assert result.timed_out is True
    assert result.exit_code == -1
    assert elapsed < 5.0


def test_run_pytest_output_truncation(tmp_path: Path) -> None:
    (tmp_path / "test_noisy.py").write_text(
        "def test_loud():\n"
        "    print('BEGIN_MARKER')\n"
        "    print('X' * 5000)\n"
        "    print('END_MARKER')\n"
        "    assert False\n",
        encoding="utf-8",
    )
    result = run_pytest(tmp_path, max_output_chars=400)
    assert result.passed is False
    assert result.truncated is True
    assert len(result.combined_output) <= 400
    assert "... [truncated " in result.combined_output


def test_run_pytest_rejects_traversal_target(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside_test.py"
    with pytest.raises(ValueError, match="escapes repository root"):
        run_pytest(tmp_path, f"../{outside.name}")


def test_run_pytest_rejects_absolute_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative to repository root"):
        run_pytest(tmp_path, "/etc/passwd")


@pytest.mark.parametrize("flag_target", ["--version", "--help", "-h"])
def test_run_pytest_blocks_flag_injection_in_target(tmp_path: Path, flag_target: str) -> None:
    result = run_pytest(tmp_path, flag_target)
    assert result.passed is False
    assert result.exit_code != 0
