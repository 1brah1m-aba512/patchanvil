"""Typed repository tools, safety guardrails, and baseline snapshots."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from patchanvil.sandbox import TestResult, run_pytest

_IGNORED_DIRS = frozenset(
    {
        ".git", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache",
        ".mypy_cache", ".patchanvil", "node_modules", "dist", "build",
    }
)


class GuardrailError(ValueError):
    """Base exception for repository safety guardrail violations."""


class PathEscapeError(GuardrailError):
    """Raised when a path escapes or violates confinement to the repository root."""


class TestFileProtectedError(GuardrailError):
    """Raised when attempting to modify a protected test file."""

    __test__ = False


class SyntaxValidationError(GuardrailError):
    """Raised when an edit introduces invalid Python syntax (and is rolled back)."""


def resolve_repo_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve rel_path inside repo_root, blocking escapes, null bytes, and absolute paths."""
    if not rel_path or "\x00" in rel_path:
        raise PathEscapeError(f"Invalid repository path: {rel_path!r}")
    if Path(rel_path).is_absolute():
        raise PathEscapeError(f"Absolute paths are not allowed: {rel_path!r}")
    root = repo_root.resolve()
    resolved = (root / rel_path).resolve()
    if not resolved.is_relative_to(root):
        raise PathEscapeError(f"Path escapes repository root: {rel_path!r}")
    return resolved


def _matches_test_pattern(rel: PurePosixPath) -> bool:
    parts = [part.lower() for part in rel.parts]
    if any(part == "tests" for part in parts):
        return True
    name = parts[-1] if parts else ""
    return (
        name == "conftest.py"
        or fnmatch.fnmatchcase(name, "test_*.py")
        or fnmatch.fnmatchcase(name, "*_test.py")
    )


def is_protected_test_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None = None,
) -> bool:
    """Return True if either the logical or resolved path points to a protected test file."""
    if _matches_test_pattern(PurePosixPath(os.path.normpath(rel_path.replace("\\", "/")))):
        return True
    root = repo_root.resolve()
    target = resolved_path.resolve() if resolved_path is not None else (root / rel_path).resolve()
    if target.is_relative_to(root):
        return _matches_test_pattern(PurePosixPath(target.relative_to(root).as_posix()))
    return False


def _unified_diff(rel_display: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel_display}",
            tofile=f"b/{rel_display}",
        )
    )


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(4096)
    except OSError:
        return True


class WorkspaceSnapshots:
    """Tracks original file bytes before first edit and supports rollback/diff."""

    def __init__(self) -> None:
        self._baselines: dict[Path, bytes] = {}

    def is_tracked(self, path: Path) -> bool:
        """Return True if a baseline snapshot exists for path."""
        return path.resolve() in self._baselines

    def untrack(self, path: Path) -> None:
        """Remove baseline tracking for path without modifying disk."""
        self._baselines.pop(path.resolve(), None)

    def capture(self, path: Path) -> None:
        """Record baseline bytes once per file before modification."""
        key = path.resolve()
        if key not in self._baselines:
            self._baselines[key] = key.read_bytes()

    def restore_file(self, path: Path) -> bool:
        """Restore a single tracked file to its baseline bytes."""
        key = path.resolve()
        if (baseline := self._baselines.get(key)) is None:
            return False
        key.write_bytes(baseline)
        return True

    def restore_all(self) -> list[Path]:
        """Restore all tracked files to baseline bytes and clear snapshot tracking."""
        restored = sorted(self._baselines)
        for path in restored:
            path.write_bytes(self._baselines[path])
        self._baselines.clear()
        return restored

    def diff(self, repo_root: Path) -> str:
        """Return a unified diff between baseline snapshots and current disk contents."""
        root = repo_root.resolve()
        chunks: list[str] = []
        for path in sorted(self._baselines):
            baseline = self._baselines[path]
            current = path.read_bytes() if path.exists() else b""
            if current == baseline:
                continue
            rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
            before = baseline.decode("utf-8", errors="replace")
            chunks.append(_unified_diff(rel, before, current.decode("utf-8", errors="replace")))
        return "".join(chunks)


@dataclass(frozen=True)
class SearchMatch:
    path: str
    line_number: int
    line: str


@dataclass(frozen=True)
class ReadFileResult:
    path: str
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool
    content: str


@dataclass(frozen=True)
class EditResult:
    path: str
    replacements: int
    diff: str


class Toolbox:
    """Guarded tool surface operating on a single target repository."""

    def __init__(
        self,
        repo_root: Path,
        *,
        timeout_seconds: float = 15.0,
        max_output_chars: int = 8_000,
        python_executable: str | None = None,
    ) -> None:
        resolved = repo_root.resolve()
        if not resolved.is_dir():
            raise NotADirectoryError(f"Repository root is not a directory: {repo_root}")
        self.repo_root = resolved
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.python_executable = python_executable
        self.snapshots = WorkspaceSnapshots()

    def _iter_files(self, base: Path) -> list[Path]:
        if base.is_file():
            return [base]
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(
                n for n in dirnames if n not in _IGNORED_DIRS and not n.endswith(".egg-info")
            )
            parent = Path(dirpath)
            for name in sorted(filenames):
                candidate = parent / name
                resolved = candidate.resolve()
                if resolved.is_relative_to(self.repo_root) and resolved.is_file():
                    files.append(candidate)
        return files

    def list_files(self, subpath: str = ".", *, max_entries: int = 200) -> list[str]:
        """List confined repository files under subpath, excluding ignored directories."""
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        base = resolve_repo_path(self.repo_root, subpath)
        if not base.exists():
            raise FileNotFoundError(f"Path not found: {subpath}")
        return [p.relative_to(self.repo_root).as_posix() for p in self._iter_files(base)][
            :max_entries
        ]

    def search_code(
        self, query: str, subpath: str = ".", *, regex: bool = False, max_matches: int = 50
    ) -> list[SearchMatch]:
        """Search confined text files under subpath using literal or regex matching."""
        if not query:
            raise ValueError("query must be non-empty")
        if max_matches <= 0:
            raise ValueError("max_matches must be positive")
        base = resolve_repo_path(self.repo_root, subpath)
        if not base.exists():
            raise FileNotFoundError(f"Path not found: {subpath}")

        pattern = re.compile(query) if regex else None
        matches: list[SearchMatch] = []
        for path in self._iter_files(base):
            if _is_binary_file(path):
                continue
            rel = path.relative_to(self.repo_root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if (pattern.search(line) is not None) if pattern is not None else (query in line):
                    matches.append(SearchMatch(path=rel, line_number=lineno, line=line))
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def read_file(
        self, path: str, *, start_line: int = 1, end_line: int | None = None, max_lines: int = 200
    ) -> ReadFileResult:
        """Read a bounded 1-indexed line slice from a confined repository file."""
        if start_line < 1 or max_lines < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("Invalid line range arguments")
        target = resolve_repo_path(self.repo_root, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: {path}")

        rel = target.relative_to(self.repo_root).as_posix()
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return ReadFileResult(rel, 1, 0, 0, False, "")
        if start_line > total:
            return ReadFileResult(rel, start_line, total, total, False, "")
        req_end = min(total, end_line) if end_line is not None else total
        act_end = min(req_end, start_line + max_lines - 1)
        return ReadFileResult(
            rel,
            start_line,
            act_end,
            total,
            act_end < req_end,
            "\n".join(lines[start_line - 1 : act_end]),
        )

    def edit_file(
        self, path: str, old_text: str, new_text: str, *, replace_all: bool = False
    ) -> EditResult:
        """Replace exact text in a non-test file with snapshot capture and syntax rollback."""
        target = resolve_repo_path(self.repo_root, path)
        if is_protected_test_path(self.repo_root, path, target):
            raise TestFileProtectedError(f"Editing protected test file is forbidden: {path}")
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: {path}")
        if not old_text:
            raise ValueError("old_text must be non-empty")

        rel = target.relative_to(self.repo_root).as_posix()
        prev_bytes = target.read_bytes()
        original = prev_bytes.decode("utf-8")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in {rel}")
        if count > 1 and not replace_all:
            raise ValueError(
                f"Expected 1 occurrence of old_text in {rel}, found {count}; "
                "provide more context or pass replace_all=True"
            )

        updated = (
            original.replace(old_text, new_text)
            if replace_all
            else original.replace(old_text, new_text, 1)
        )
        was_tracked = self.snapshots.is_tracked(target)
        self.snapshots.capture(target)
        target.write_bytes(updated.encode("utf-8"))
        if target.suffix == ".py":
            try:
                ast.parse(updated, filename=rel)
            except SyntaxError as exc:
                target.write_bytes(prev_bytes)
                if not was_tracked:
                    self.snapshots.untrack(target)
                raise SyntaxValidationError(
                    f"Syntax error in {rel} (line {exc.lineno}): {exc.msg}"
                ) from exc

        return EditResult(rel, count if replace_all else 1, _unified_diff(rel, original, updated))

    def run_tests(
        self, test_target: str | None = None, *, timeout_seconds: float | None = None
    ) -> TestResult:
        """Run pytest confined to repo_root with optional validated test target."""
        normalized: str | None = None
        if test_target is not None:
            path_part, sep, node_part = test_target.partition("::")
            resolved = resolve_repo_path(self.repo_root, path_part)
            rel = resolved.relative_to(self.repo_root).as_posix()
            normalized = f"{rel}{sep}{node_part}" if sep else rel
        return run_pytest(
            self.repo_root,
            normalized,
            timeout_seconds=self.timeout_seconds if timeout_seconds is None else timeout_seconds,
            max_output_chars=self.max_output_chars,
            python_executable=self.python_executable,
        )

    def rollback_all(self) -> list[Path]:
        """Restore all edited files to their baseline snapshots."""
        return self.snapshots.restore_all()

    def get_diff(self) -> str:
        """Return unified diff across all snapshotted files relative to baseline."""
        return self.snapshots.diff(self.repo_root)
