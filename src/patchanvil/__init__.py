"""Test-driven bug-fixing CLI agent in pure Python."""

from patchanvil.agent import (
    TOOL_DEFINITIONS,
    AgentConfig,
    AgentResult,
    BugFixerAgent,
    compute_auto_token_budget,
)
from patchanvil.llm import (
    GeminiClient,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    MockLLMClient,
    OpenAICompatibleClient,
    TokenUsage,
    ToolCall,
    create_llm_client,
)
from patchanvil.sandbox import TestResult, run_pytest, truncate_output
from patchanvil.tools import (
    EditResult,
    GuardrailError,
    PathEscapeError,
    ReadFileResult,
    SearchMatch,
    SensitivePathError,
    SyntaxValidationError,
    TestFileProtectedError,
    Toolbox,
    WorkspaceSnapshots,
    is_protected_test_path,
    is_sensitive_path,
    resolve_repo_path,
)
from patchanvil.trace import RunTrace, TraceStep

__version__ = "0.1.0"

__all__ = [
    "TOOL_DEFINITIONS",
    "AgentConfig",
    "AgentResult",
    "BugFixerAgent",
    "EditResult",
    "GeminiClient",
    "GuardrailError",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "Message",
    "MockLLMClient",
    "OpenAICompatibleClient",
    "PathEscapeError",
    "ReadFileResult",
    "RunTrace",
    "SearchMatch",
    "SensitivePathError",
    "SyntaxValidationError",
    "TestFileProtectedError",
    "TestResult",
    "TokenUsage",
    "Toolbox",
    "ToolCall",
    "TraceStep",
    "WorkspaceSnapshots",
    "__version__",
    "compute_auto_token_budget",
    "create_llm_client",
    "is_protected_test_path",
    "is_sensitive_path",
    "resolve_repo_path",
    "run_pytest",
    "truncate_output",
]
