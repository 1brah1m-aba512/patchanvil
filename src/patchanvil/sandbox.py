"""Sandboxed pytest subprocess runner with timeout and output caps."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestResult:
    """Result of executing pytest in a target repository."""

    __test__ = False

    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool
    duration_seconds: float
    command: tuple[str, ...]

    @property
    def combined_output(self) -> str:
        """Join non-empty stdout and stderr into a single observation string."""
        return "\n".join(part for part in (self.stdout, self.stderr) if part)


def truncate_output(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text to at most max_chars, preserving 40% head and 60% tail."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False

    probe = f"\n... [truncated {len(text)} chars] ...\n"
    if max_chars <= len(probe):
        return text[:max_chars], True

    available = max_chars - len(probe)
    head_len = int(available * 0.4)
    tail_len = available - head_len
    marker = f"\n... [truncated {len(text) - head_len - tail_len} chars] ...\n"
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{text[:head_len]}{marker}{tail}", True


def _validate_test_target(repo_root: Path, test_target: str) -> str:
    if not test_target or "\x00" in test_target:
        raise ValueError(f"Invalid test target: {test_target!r}")
    path_part, sep, node_part = test_target.partition("::")
    if not path_part:
        raise ValueError(f"Invalid test target: {test_target!r}")
    if Path(path_part).is_absolute():
        raise ValueError(f"Test target must be relative to repository root: {test_target!r}")
    resolved = (repo_root / path_part).resolve()
    if not resolved.is_relative_to(repo_root):
        raise ValueError(f"Test target escapes repository root: {test_target!r}")
    rel_target = resolved.relative_to(repo_root).as_posix()
    if rel_target.startswith("-"):
        rel_target = f"./{rel_target}"
    return f"{rel_target}{sep}{node_part}" if sep else rel_target


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        with suppress(ProcessLookupError):
            proc.kill()


def _truncate_streams(raw_out: str, raw_err: str, max_output_chars: int) -> tuple[str, str, bool]:
    if max_output_chars <= 0:
        return "", "", bool(raw_out or raw_err)
    sep_cost = 1 if (raw_out and raw_err) else 0
    if len(raw_out) + len(raw_err) + sep_cost <= max_output_chars:
        return raw_out, raw_err, False

    budget = max(0, max_output_chars - sep_cost)
    if not raw_err:
        out_budget, err_budget = max_output_chars, 0
    elif not raw_out:
        out_budget, err_budget = 0, max_output_chars
    elif budget == 0:
        return raw_out[:max_output_chars], "", True
    else:
        err_budget = min(len(raw_err), budget // 3 or 1)
        out_budget = budget - err_budget
        if len(raw_out) < out_budget:
            err_budget = min(len(raw_err), budget - len(raw_out))
            out_budget = len(raw_out)

    stdout, out_trunc = truncate_output(raw_out, out_budget)
    stderr, err_trunc = truncate_output(raw_err, err_budget)
    return stdout, stderr, (out_trunc or err_trunc)


def run_pytest(
    repo_root: Path,
    test_target: str | None = None,
    *,
    timeout_seconds: float = 15.0,
    max_output_chars: int = 8_000,
    python_executable: str | None = None,
    extra_args: Sequence[str] = (),
) -> TestResult:
    """Run pytest inside repo_root with strict timeout and output truncation."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if max_output_chars < 0:
        raise ValueError("max_output_chars must be non-negative")
    root = repo_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {repo_root}")

    cmd = [python_executable or sys.executable, "-m", "pytest", "-q", "--tb=short", *extra_args]
    if test_target is not None:
        cmd.extend(["--", _validate_test_target(root, test_target)])

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)

    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
        start_new_session=(os.name == "posix"),
    )
    timed_out = False
    try:
        raw_out, raw_err = proc.communicate(timeout=timeout_seconds)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out, exit_code = True, -1
        _terminate_process(proc)
        raw_out, raw_err = proc.communicate()

    stdout, stderr, truncated = _truncate_streams(raw_out, raw_err, max_output_chars)
    return TestResult(
        passed=(not timed_out) and (exit_code == 0),
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        truncated=truncated,
        duration_seconds=time.monotonic() - start,
        command=tuple(cmd),
    )
