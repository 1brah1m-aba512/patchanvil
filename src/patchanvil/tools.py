"""Typed repository tools, safety guardrails, and baseline snapshots."""

from __future__ import annotations

import difflib
import fnmatch
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from patchanvil.sandbox import TestResult, run_pytest

_SENSITIVE_DIRS = frozenset({".git", ".patchanvil"})
_IGNORED_DIRS = frozenset(
    {
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "dist",
        "build",
    }
)
_ALLOWED_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})
_SENSITIVE_FILENAMES = frozenset(
    {
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".htpasswd",
        ".git-credentials",
    }
)
_SENSITIVE_PATTERNS = (
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
)
_TEST_DIRS = frozenset({"test", "tests", "testing"})
_TEST_FILENAMES = frozenset({"conftest.py", "test.py", "tests.py"})
_PROTECTED_CONFIG_FILES = frozenset(
    {
        "pyproject.toml",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "setup.cfg",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)


class GuardrailError(ValueError):
    """Base exception for repository safety guardrail violations."""


class PathEscapeError(GuardrailError):
    """Raised when a path escapes or violates confinement to the repository root."""


class SensitivePathError(GuardrailError):
    """Raised when attempting to access a sensitive or credential file."""


class TestFileProtectedError(GuardrailError):
    """Raised when attempting to modify a protected test or configuration file."""

    __test__ = False


class SyntaxValidationError(GuardrailError):
    """Raised when an edit introduces invalid Python syntax."""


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


def _normalize_rel(rel_path: str) -> PurePosixPath:
    return PurePosixPath(os.path.normpath(rel_path.replace("\\", "/")))


def _matches_sensitive_pattern(rel: PurePosixPath) -> bool:
    parts = [part.lower() for part in rel.parts]
    if any(part in _SENSITIVE_DIRS for part in parts):
        return True
    if not parts:
        return False
    name = parts[-1]
    if (name == ".env" or name.startswith(".env.")) and name not in _ALLOWED_ENV_TEMPLATES:
        return True
    if name in _SENSITIVE_FILENAMES:
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _SENSITIVE_PATTERNS)


def _matches_ignored_dir_pattern(rel: PurePosixPath) -> bool:
    return any(
        part.lower() in _IGNORED_DIRS or part.lower().endswith(".egg-info") for part in rel.parts
    )


def _matches_test_pattern(rel: PurePosixPath) -> bool:
    parts = [part.lower() for part in rel.parts]
    if any(part in _TEST_DIRS for part in parts):
        return True
    name = parts[-1] if parts else ""
    return (
        name in _TEST_FILENAMES
        or fnmatch.fnmatchcase(name, "test_*.py")
        or fnmatch.fnmatchcase(name, "*_test.py")
        or fnmatch.fnmatchcase(name, "*_tests.py")
    )


def _matches_config_pattern(rel: PurePosixPath) -> bool:
    name = rel.parts[-1].lower() if rel.parts else ""
    return name in _PROTECTED_CONFIG_FILES or fnmatch.fnmatchcase(name, "*.pth")


def _check_dual_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None,
    matcher: object,
) -> bool:
    if matcher(_normalize_rel(rel_path)):  # type: ignore[operator]
        return True
    root = repo_root.resolve()
    target = resolved_path.resolve() if resolved_path is not None else (root / rel_path).resolve()
    if target.is_relative_to(root):
        return bool(matcher(PurePosixPath(target.relative_to(root).as_posix())))  # type: ignore[operator]
    return False


def is_sensitive_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None = None,
) -> bool:
    """Return True if either the logical or resolved path points to a sensitive path."""
    return _check_dual_path(repo_root, rel_path, resolved_path, _matches_sensitive_pattern)


def _is_ignored_dir_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None = None,
) -> bool:
    return _check_dual_path(repo_root, rel_path, resolved_path, _matches_ignored_dir_pattern)


def is_protected_test_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None = None,
) -> bool:
    """Return True if either the logical or resolved path points to a protected test file."""
    return _check_dual_path(repo_root, rel_path, resolved_path, _matches_test_pattern)


def _is_protected_config_path(
    repo_root: Path,
    rel_path: str,
    resolved_path: Path | None = None,
) -> bool:
    return _check_dual_path(repo_root, rel_path, resolved_path, _matches_config_pattern)


def _split_lines(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _unified_diff(rel_display: str, before: str, after: str) -> str:
    out: list[str] = []
    for line in difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{rel_display}",
        tofile=f"b/{rel_display}",
    ):
        out.append(line)
        if not line.endswith("\n"):
            out.append("\n\\ No newline at end of file\n")
    return "".join(out)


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
        link_key = path.parent.resolve() / path.name
        if link_key in self._baselines:
            key = link_key
        else:
            key = path.resolve()
        if (baseline := self._baselines.get(key)) is None:
            return False
        if key.is_symlink():
            key.unlink()
        key.write_bytes(baseline)
        return True

    def restore_all(self) -> list[Path]:
        """Restore all tracked files to baseline bytes and clear snapshot tracking."""
        restored: list[Path] = []
        errors: list[str] = []
        for path in sorted(self._baselines):
            baseline = self._baselines[path]
            try:
                if path.is_symlink():
                    path.unlink()
                path.write_bytes(baseline)
            except OSError as exc:
                errors.append(f"{path}: {exc}")
            else:
                self._baselines.pop(path, None)
                restored.append(path)
        if errors:
            raise OSError(f"Failed to restore {len(errors)} file(s): {'; '.join(errors)}")
        return restored

    def diff(self, repo_root: Path) -> str:
        """Return a unified diff between baseline snapshots and current disk contents."""
        root = repo_root.resolve()
        chunks: list[str] = []
        for path in sorted(self._baselines):
            if path.is_symlink():
                raise PathEscapeError(f"Tracked file replaced by symlink: {path}")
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

    def _check_access(self, rel_path: str) -> Path:
        target = resolve_repo_path(self.repo_root, rel_path)
        if is_sensitive_path(self.repo_root, rel_path, target):
            raise SensitivePathError(f"Access to sensitive path is forbidden: {rel_path}")
        if _is_ignored_dir_path(self.repo_root, rel_path, target):
            raise PathEscapeError(f"Access to ignored directory is forbidden: {rel_path}")
        return target

    def _check_hardlink_aliases(self, target: Path, rel_path: str) -> None:
        st = target.stat()
        if st.st_nlink <= 1:
            return
        target_id = (st.st_dev, st.st_ino)
        for dirpath, dirnames, filenames in os.walk(self.repo_root, followlinks=False):
            dirnames[:] = sorted(
                n
                for n in dirnames
                if n.lower() not in _IGNORED_DIRS and not n.lower().endswith(".egg-info")
            )
            parent = Path(dirpath)
            for name in sorted(filenames):
                cand = parent / name
                try:
                    cst = cand.lstat()
                except OSError:
                    continue
                if (cst.st_dev, cst.st_ino) != target_id:
                    continue
                rel_cand = cand.relative_to(self.repo_root).as_posix()
                if is_sensitive_path(self.repo_root, rel_cand, cand):
                    raise SensitivePathError(
                        f"Editing hardlink to sensitive file is forbidden: {rel_path}"
                    )
                if is_protected_test_path(
                    self.repo_root, rel_cand, cand
                ) or _is_protected_config_path(self.repo_root, rel_cand, cand):
                    raise TestFileProtectedError(
                        f"Editing hardlink to protected file is forbidden: {rel_path}"
                    )

    def _iter_files(self, base: Path) -> list[Path]:
        if base.is_file():
            rel = base.relative_to(self.repo_root).as_posix()
            if is_sensitive_path(self.repo_root, rel, base) or _is_ignored_dir_path(
                self.repo_root, rel, base
            ):
                return []
            return [base]
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            parent = Path(dirpath)
            kept_dirs: list[str] = []
            for name in sorted(dirnames):
                cand_dir = parent / name
                rel_dir = cand_dir.relative_to(self.repo_root).as_posix()
                resolved_dir = cand_dir.resolve()
                if is_sensitive_path(
                    self.repo_root, rel_dir, resolved_dir
                ) or _is_ignored_dir_path(self.repo_root, rel_dir, resolved_dir):
                    continue
                kept_dirs.append(name)
            dirnames[:] = kept_dirs
            for name in sorted(filenames):
                candidate = parent / name
                rel_cand = candidate.relative_to(self.repo_root).as_posix()
                resolved = candidate.resolve()
                if not resolved.is_relative_to(self.repo_root) or not resolved.is_file():
                    continue
                if is_sensitive_path(
                    self.repo_root, rel_cand, resolved
                ) or _is_ignored_dir_path(self.repo_root, rel_cand, resolved):
                    continue
                files.append(candidate)
        return files

    def list_files(self, subpath: str = ".", *, max_entries: int = 200) -> list[str]:
        """List confined repository files under subpath, excluding ignored directories."""
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        base = self._check_access(subpath)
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
        base = self._check_access(subpath)
        if not base.exists():
            raise FileNotFoundError(f"Path not found: {subpath}")

        pattern = re.compile(query) if regex else None
        matches: list[SearchMatch] = []
        for path in self._iter_files(base):
            if _is_binary_file(path):
                continue
            rel = path.relative_to(self.repo_root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(_split_lines(text), start=1):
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
        target = self._check_access(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: {path}")
        if _is_binary_file(target):
            raise ValueError(f"Cannot read binary file: {path}")

        rel = target.relative_to(self.repo_root).as_posix()
        lines = _split_lines(target.read_text(encoding="utf-8", errors="replace"))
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
        """Replace exact text in a non-test file with snapshot capture and syntax check."""
        target = self._check_access(path)
        if is_protected_test_path(self.repo_root, path, target) or _is_protected_config_path(
            self.repo_root, path, target
        ):
            raise TestFileProtectedError(f"Editing protected test file is forbidden: {path}")
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: {path}")
        self._check_hardlink_aliases(target, path)
        if _is_binary_file(target):
            raise ValueError(f"Cannot edit binary file: {path}")
        if not old_text:
            raise ValueError("old_text must be non-empty")

        rel = target.relative_to(self.repo_root).as_posix()
        prev_bytes = target.read_bytes()
        try:
            original = prev_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        if (
            original.count(old_text) == 0
            and "\r\n" in original
            and "\r\n" not in old_text
            and "\n" in old_text
        ):
            old_text = old_text.replace("\n", "\r\n")
            new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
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
        try:
            updated_bytes = updated.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"Replacement produces invalid UTF-8 text in {rel}: {exc}") from exc
        if target.suffix.lower() == ".py":
            try:
                compile(updated_bytes, rel, "exec")
            except (SyntaxError, ValueError) as exc:
                detail = (
                    f"(line {exc.lineno}): {exc.msg}" if isinstance(exc, SyntaxError) else str(exc)
                )
                raise SyntaxValidationError(f"Syntax error in {rel} {detail}") from exc

        self.snapshots.capture(target)
        target.write_bytes(updated_bytes)
        return EditResult(rel, count if replace_all else 1, _unified_diff(rel, original, updated))

    def normalize_test_target(self, test_target: str | None) -> str | None:
        """Validate and normalize a repo-relative pytest target or nodeid."""
        if test_target is None:
            return None
        if not isinstance(test_target, str) or not test_target or "\x00" in test_target:
            raise PathEscapeError(f"Invalid test target: {test_target!r}")
        path_part, sep, node_part = test_target.partition("::")
        if "\x00" in node_part:
            raise PathEscapeError(f"Invalid test target: {test_target!r}")
        resolved = self._check_access(path_part)
        rel = resolved.relative_to(self.repo_root).as_posix()
        return f"{rel}{sep}{node_part}" if sep else rel

    def run_tests(
        self, test_target: str | None = None, *, timeout_seconds: float | None = None
    ) -> TestResult:
        """Run pytest confined to repo_root with optional validated test target."""
        normalized = self.normalize_test_target(test_target)
        if timeout_seconds is None:
            effective_timeout = self.timeout_seconds
        else:
            if (
                isinstance(timeout_seconds, bool)
                or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0
            ):
                raise ValueError("timeout_seconds must be a finite positive number")
            effective_timeout = min(float(timeout_seconds), self.timeout_seconds)
        return run_pytest(
            self.repo_root,
            normalized,
            timeout_seconds=effective_timeout,
            max_output_chars=self.max_output_chars,
            python_executable=self.python_executable,
        )

    def rollback_all(self) -> list[Path]:
        """Restore all edited files to their baseline snapshots."""
        return self.snapshots.restore_all()

    def get_diff(self) -> str:
        """Return unified diff across all snapshotted files relative to baseline."""
        return self.snapshots.diff(self.repo_root)
