"""Unit tests for patchanvil.sandbox."""

from __future__ import annotations

import os
import signal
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


@pytest.mark.parametrize("bad_timeout", [0, -1, float("nan"), float("inf"), True, False])
def test_run_pytest_rejects_invalid_timeout(tmp_path: Path, bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        run_pytest(tmp_path, timeout_seconds=bad_timeout)


@pytest.mark.parametrize("bad_cap", [-1, True, False])
def test_run_pytest_rejects_invalid_max_output_chars(tmp_path: Path, bad_cap: int) -> None:
    with pytest.raises(ValueError, match="max_output_chars"):
        run_pytest(tmp_path, max_output_chars=bad_cap)


def test_run_pytest_strips_secrets_and_dangerous_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, val in (
        ("GEMINI_API_KEY", "g-secret"),
        ("OPENROUTER_API_KEY", "or-secret"),
        ("AWS_SECRET_ACCESS_KEY", "aws-secret"),
        ("GITHUB_TOKEN", "gh-secret"),
        ("PYTEST_ADDOPTS", "--version"),
        ("PYTHONOPTIMIZE", "2"),
        ("PYTHONPATH", "/evil/path"),
    ):
        monkeypatch.setenv(key, val)
    monkeypatch.setenv("LC_CTYPE", "C.UTF-8")

    (tmp_path / "test_env.py").write_text(
        "import os\n\n"
        "def test_clean_env():\n"
        "    for key in (\n"
        "        'GEMINI_API_KEY',\n"
        "        'OPENROUTER_API_KEY',\n"
        "        'AWS_SECRET_ACCESS_KEY',\n"
        "        'GITHUB_TOKEN',\n"
        "        'PYTEST_ADDOPTS',\n"
        "        'PYTHONOPTIMIZE',\n"
        "        'PYTHONPATH',\n"
        "    ):\n"
        "        assert key not in os.environ, f'leaked {key}'\n"
        "    assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'\n"
        "    assert os.environ.get('LC_CTYPE') == 'C.UTF-8'\n"
        "    assert __debug__ is True\n",
        encoding="utf-8",
    )
    result = run_pytest(tmp_path)
    assert result.passed is True, result.combined_output


def test_run_pytest_isolates_ancestor_conftest(tmp_path: Path) -> None:
    marker = tmp_path / "ancestor_loaded.txt"
    (tmp_path / "conftest.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('boom')\n"
        "raise RuntimeError('ancestor conftest must not load')\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")

    result = run_pytest(repo)
    assert result.passed is True, result.combined_output
    assert not marker.exists()
    assert f"--rootdir={repo.resolve()}" in result.command
    assert f"--confcutdir={repo.resolve()}" in result.command


def test_run_pytest_stream_cap_marks_truncated(tmp_path: Path) -> None:
    (tmp_path / "test_huge.py").write_text(
        "def test_flood():\n"
        "    print('HEAD_START')\n"
        "    print('Z' * 100000)\n"
        "    print('TAIL_END')\n",
        encoding="utf-8",
    )
    result = run_pytest(tmp_path, max_output_chars=1_000, extra_args=("-s",))
    assert result.passed is True
    assert result.truncated is True
    assert "HEAD_START" in result.stdout
    assert "TAIL_END" in result.stdout


def test_run_pytest_keyboard_interrupt_kills_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess as sp

    killed = False
    real_popen = sp.Popen

    class _InterruptingPopen(real_popen):  # type: ignore[misc]
        def wait(self, timeout: float | None = None) -> int:
            nonlocal killed
            if not killed:
                killed = True
                raise KeyboardInterrupt("boom")
            return super().wait(timeout=timeout)

    monkeypatch.setattr(sp, "Popen", _InterruptingPopen)
    (tmp_path / "test_sleep.py").write_text(
        "import time\n\ndef test_sleep():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyboardInterrupt):
        run_pytest(tmp_path, timeout_seconds=10.0)
    assert killed is True


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-session test")
def test_run_pytest_grandchild_holding_fd_does_not_hang(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    (tmp_path / "test_fd.py").write_text(
        "import subprocess, sys\n"
        "from pathlib import Path\n\n"
        "def test_spawn():\n"
        "    p = subprocess.Popen(\n"
        "        [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "        start_new_session=True,\n"
        "    )\n"
        f"    Path({str(pid_file)!r}).write_text(str(p.pid))\n",
        encoding="utf-8",
    )
    start = time.monotonic()
    try:
        result = run_pytest(tmp_path, timeout_seconds=10.0)
        elapsed = time.monotonic() - start
        assert result.passed is True
        assert elapsed < 5.0
    finally:
        if pid_file.is_file():
            try:
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass
