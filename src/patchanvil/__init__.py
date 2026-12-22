"""Test-driven bug-fixing CLI agent in pure Python."""

from patchanvil.sandbox import TestResult, run_pytest, truncate_output
from patchanvil.tools import (
    EditResult,
    GuardrailError,
    PathEscapeError,
    ReadFileResult,
    SearchMatch,
    SyntaxValidationError,
    TestFileProtectedError,
    Toolbox,
    WorkspaceSnapshots,
    is_protected_test_path,
    resolve_repo_path,
)

__version__ = "0.1.0"

__all__ = [
    "EditResult",
    "GuardrailError",
    "PathEscapeError",
    "ReadFileResult",
    "SearchMatch",
    "SyntaxValidationError",
    "TestFileProtectedError",
    "TestResult",
    "Toolbox",
    "WorkspaceSnapshots",
    "__version__",
    "is_protected_test_path",
    "resolve_repo_path",
    "run_pytest",
    "truncate_output",
]
