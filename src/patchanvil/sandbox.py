"""Sandboxed pytest subprocess runner with timeout and output caps."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

_SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "TZ",
        "VIRTUAL_ENV",
        "NO_COLOR",
        "FORCE_COLOR",
        "CI",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
    }
)
_READ_CHUNK_CHARS = 4096
_STREAM_JOIN_TIMEOUT = 1.0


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


def _build_safe_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _SAFE_ENV_KEYS or key.upper().startswith("LC_")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class _BoundedStreamBuffer:
    """Thread-safe bounded head+tail character buffer for subprocess pipes."""

    def __init__(self, cap_chars: int) -> None:
        self._cap = max(0, cap_chars)
        self._head_cap = int(self._cap * 0.4)
        self._tail_cap = self._cap - self._head_cap
        self._head: list[str] = []
        self._head_len = 0
        self._tail: deque[str] = deque()
        self._tail_len = 0
        self._total = 0
        self._truncated = False
        self._lock = threading.Lock()

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            self._total += len(chunk)
            if self._cap == 0:
                self._truncated = True
                return
            rem = chunk
            if self._head_len < self._head_cap:
                take = min(len(rem), self._head_cap - self._head_len)
                self._head.append(rem[:take])
                self._head_len += take
                rem = rem[take:]
            if not rem:
                return
            if self._tail_cap == 0:
                self._truncated = True
                return
            self._tail.append(rem)
            self._tail_len += len(rem)
            if self._tail_len > self._tail_cap:
                self._truncated = True
                excess = self._tail_len - self._tail_cap
                while excess > 0 and self._tail:
                    front = self._tail[0]
                    if len(front) <= excess:
                        self._tail.popleft()
                        self._tail_len -= len(front)
                        excess -= len(front)
                    else:
                        self._tail[0] = front[excess:]
                        self._tail_len -= excess
                        excess = 0

    def snapshot(self) -> tuple[str, bool]:
        with self._lock:
            head_text = "".join(self._head)
            tail_text = "".join(self._tail)
            if not self._truncated:
                return f"{head_text}{tail_text}", False
            dropped = self._total - len(head_text) - len(tail_text)
            if self._cap == 0:
                return "", True
            marker = f"\n... [truncated {dropped} chars] ...\n"
            return f"{head_text}{marker}{tail_text}", True


def _drain_stream(stream: object, buffer: _BoundedStreamBuffer) -> None:
    read = getattr(stream, "read", None)
    if read is None:
        return
    try:
        while True:
            chunk = read(_READ_CHUNK_CHARS)
            if not chunk:
                break
            buffer.append(chunk)
    except (OSError, ValueError):
        return


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        with suppress(ProcessLookupError, PermissionError):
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
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite positive number")
    if (
        isinstance(max_output_chars, bool)
        or not isinstance(max_output_chars, int)
        or max_output_chars < 0
    ):
        raise ValueError("max_output_chars must be a non-negative integer")
    root = repo_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {repo_root}")

    cmd = [
        python_executable or sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        f"--rootdir={root}",
        f"--confcutdir={root}",
        *extra_args,
    ]
    if test_target is not None:
        cmd.extend(["--", _validate_test_target(root, test_target)])

    env = _build_safe_env()
    stream_cap = max(max_output_chars * 4, 65_536)
    out_buf = _BoundedStreamBuffer(stream_cap)
    err_buf = _BoundedStreamBuffer(stream_cap)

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
    out_thread = threading.Thread(target=_drain_stream, args=(proc.stdout, out_buf), daemon=True)
    err_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, err_buf), daemon=True)
    out_thread.start()
    err_thread.start()

    timed_out = False
    exit_code = -1
    try:
        try:
            exit_code = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out, exit_code = True, -1
            _terminate_process(proc)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.0)
        except BaseException:
            _terminate_process(proc)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.0)
            raise
    finally:
        out_thread.join(timeout=_STREAM_JOIN_TIMEOUT)
        err_thread.join(timeout=_STREAM_JOIN_TIMEOUT)
        if not out_thread.is_alive() and proc.stdout is not None:
            with suppress(OSError, ValueError):
                proc.stdout.close()
        if not err_thread.is_alive() and proc.stderr is not None:
            with suppress(OSError, ValueError):
                proc.stderr.close()

    raw_out, out_stream_trunc = out_buf.snapshot()
    raw_err, err_stream_trunc = err_buf.snapshot()
    stdout, stderr, truncated = _truncate_streams(raw_out, raw_err, max_output_chars)
    return TestResult(
        passed=(not timed_out) and (exit_code == 0),
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        truncated=truncated or out_stream_trunc or err_stream_trunc,
        duration_seconds=time.monotonic() - start,
        command=tuple(cmd),
    )
