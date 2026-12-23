"""Bounded test-driven bug-fixing agent loop with auto-verify and rollback."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from patchanvil.llm import LLMClient, Message, ToolCall
from patchanvil.sandbox import TestResult
from patchanvil.tools import GuardrailError, Toolbox
from patchanvil.trace import RunTrace, TraceStep

_SYSTEM_PROMPT = (
    "You are patchanvil, a focused bug-fixing agent. Diagnose and fix failing pytest tests "
    "with minimal edits to source code. Never modify test files (tests/**, test_*.py, "
    "*_test.py, conftest.py) or pytest/build configs. The baseline failure is already "
    "provided — do not re-run run_tests before making an edit, and avoid reading unrelated "
    "docs or changelogs. Inspect only the relevant source and test code, then call "
    "edit_file promptly. After every edit_file call, pytest runs automatically and its "
    "output is returned to you."
)
_NUDGE = "Tests are still failing. Call a tool to inspect or edit code."
_NON_FATAL = (ValueError, OSError, TypeError, re.error)
_MAX_LIST_ENTRIES = 200
_MAX_SEARCH_MATCHES = 50
_MAX_READ_LINES = 200


def _decl(name: str, desc: str, props: dict[str, str], req: Sequence[str] = ()) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "object",
        "properties": {k: {"type": v} for k, v in props.items()},
    }
    if req:
        params["required"] = list(req)
    return {"name": name, "description": desc, "parameters": params}


TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    _decl("list_files", "List non-ignored repository files.",
          {"subpath": "string", "max_entries": "integer"}),
    _decl("search_code", "Search text files for a literal string or regex.",
          {"query": "string", "subpath": "string", "regex": "boolean", "max_matches": "integer"},
          ["query"]),
    _decl("read_file", "Read a bounded 1-indexed line slice from a repository file.",
          {"path": "string", "start_line": "integer", "end_line": "integer",
           "max_lines": "integer"}, ["path"]),
    _decl("edit_file", "Replace exact text in a non-test file with syntax check and rollback.",
          {"path": "string", "old_text": "string", "new_text": "string", "replace_all": "boolean"},
          ["path", "old_text", "new_text"]),
    _decl("run_tests", "Run pytest inside the repository, optionally targeting a test path.",
          {"test_target": "string", "timeout_seconds": "number"}),
)


def compute_auto_token_budget(
    prompt_chars: int,
    schema_chars: int,
    max_steps: int,
    *,
    min_tokens: int = 32_000,
    max_tokens: int = 128_000,
) -> int:
    """Estimate a repo-aware token budget scaled by initial prompt, tool schemas, and steps."""
    base = max(1, (prompt_chars + schema_chars) // 4)
    projected = sum(base + 1_200 * step for step in range(max_steps))
    return max(min_tokens, min(max_tokens, projected))


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 8
    max_tokens: int | None = None
    timeout_seconds: float = 15.0
    max_output_chars: int = 8_000
    test_target: str | None = None
    keep_changes: bool = True
    python_executable: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError("max_steps must be an integer >= 1")
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be an integer >= 1 or None")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a finite positive number")
        if (
            isinstance(self.max_output_chars, bool)
            or not isinstance(self.max_output_chars, int)
            or self.max_output_chars < 0
        ):
            raise ValueError("max_output_chars must be a non-negative integer")


@dataclass(frozen=True)
class AgentResult:
    passed: bool
    status: str
    patch_diff: str
    applied: bool
    trace: RunTrace


def _fmt_test(result: TestResult) -> str:
    label = "PASSED" if result.passed else ("TIMED OUT" if result.timed_out else "FAILED")
    head = f"{label} (exit={result.exit_code}, {result.duration_seconds:.2f}s)"
    return f"{head}\n{result.combined_output}" if result.combined_output else head


def _clamp_int(args: dict[str, Any], key: str, max_val: int) -> None:
    if key not in args:
        return
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{key} must be a positive integer")
    args[key] = min(val, max_val)


def _validate_opt_int(args: dict[str, Any], key: str) -> None:
    if key not in args or args[key] is None:
        return
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer")


def _dispatch(box: Toolbox, call: ToolCall) -> tuple[str, str]:
    if not isinstance(call.arguments, dict):
        raise TypeError("Tool arguments must be a JSON object")
    args = dict(call.arguments)
    if call.name == "list_files":
        _clamp_int(args, "max_entries", _MAX_LIST_ENTRIES)
        files = box.list_files(**args)
        return f"Listed {len(files)} file(s)", "\n".join(files) or "(no files)"
    if call.name == "search_code":
        _clamp_int(args, "max_matches", _MAX_SEARCH_MATCHES)
        hits = box.search_code(**args)
        body = "\n".join(f"{h.path}:{h.line_number}: {h.line}" for h in hits)
        return f"Found {len(hits)} match(es)", body or "(no matches)"
    if call.name == "read_file":
        _validate_opt_int(args, "start_line")
        _validate_opt_int(args, "end_line")
        _clamp_int(args, "max_lines", _MAX_READ_LINES)
        res = box.read_file(**args)
        flag = ", truncated" if res.truncated else ""
        head = f"{res.path} (lines {res.start_line}-{res.end_line}/{res.total_lines}{flag})"
        return f"Read {head}", f"{head}\n{res.content}"
    if call.name == "edit_file":
        res = box.edit_file(**args)
        head = f"Edited {res.path} ({res.replacements} replacement(s))"
        return head, f"{head}\n{res.diff}"
    raise ValueError(f"Unknown tool: {call.name}")


class BugFixerAgent:
    """Test-driven agent loop pairing Toolbox guardrails with an LLMClient."""

    def __init__(self, repo_root: Path, llm: LLMClient, config: AgentConfig | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.llm = llm
        self.config = config or AgentConfig()

    def _run_tool(
        self, box: Toolbox, call: ToolCall, step: int, tokens: int, steps: list[TraceStep]
    ) -> tuple[Message, bool, bool]:
        t0 = time.monotonic()
        args = dict(call.arguments) if isinstance(call.arguments, dict) else {}

        def rec(action: str, outcome: str, summary: str, dur: float, tok: int = 0) -> None:
            steps.append(TraceStep(step, action, outcome, summary, call.name, args, dur, tok))

        try:
            if call.name == "run_tests":
                if not isinstance(call.arguments, dict):
                    raise TypeError("Tool arguments must be a JSON object")
                run_args = dict(call.arguments)
                if "timeout_seconds" in run_args and run_args["timeout_seconds"] is not None:
                    raw_timeout = run_args["timeout_seconds"]
                    if (
                        isinstance(raw_timeout, bool)
                        or not isinstance(raw_timeout, (int, float))
                        or not math.isfinite(raw_timeout)
                        or raw_timeout <= 0
                    ):
                        raise ValueError("timeout_seconds must be a finite positive number")
                    run_args["timeout_seconds"] = min(
                        float(raw_timeout), self.config.timeout_seconds
                    )
                res = box.run_tests(**run_args)
                out = "passed" if res.passed else "failed"
                rec("tool_call", out, f"pytest {out} (exit={res.exit_code})",
                    time.monotonic() - t0, tokens)
                won = res.passed and (
                    box.normalize_test_target(run_args.get("test_target"))
                    == box.normalize_test_target(self.config.test_target)
                )
                return (
                    Message("tool", _fmt_test(res), tool_name=call.name, tool_call_id=call.call_id),
                    False,
                    won,
                )
            summary, obs = _dispatch(box, call)
            rec("tool_call", "ok", summary, time.monotonic() - t0, tokens)
            if call.name == "edit_file":
                verify = box.run_tests(self.config.test_target)
                v_out = "passed" if verify.passed else "failed"
                steps.append(TraceStep(
                    step, "auto_verify", v_out,
                    f"Auto-verify pytest {v_out} (exit={verify.exit_code})",
                    duration_seconds=verify.duration_seconds,
                ))
                body = f"{obs}\nAuto-verify:\n{_fmt_test(verify)}"
                return (
                    Message("tool", body, tool_name=call.name, tool_call_id=call.call_id),
                    False,
                    verify.passed,
                )
            return (
                Message("tool", obs, tool_name=call.name, tool_call_id=call.call_id),
                False,
                False,
            )
        except GuardrailError as exc:
            rec("tool_call", "blocked", str(exc), time.monotonic() - t0, tokens)
            body = f"BLOCKED ({type(exc).__name__}): {exc}"
            return (
                Message("tool", body, tool_name=call.name, tool_call_id=call.call_id),
                True,
                False,
            )
        except _NON_FATAL as exc:
            rec("tool_call", "error", str(exc), time.monotonic() - t0, tokens)
            body = f"ERROR ({type(exc).__name__}): {exc}"
            return (
                Message("tool", body, tool_name=call.name, tool_call_id=call.call_id),
                False,
                False,
            )

    def run(self, *, confirm_apply: Callable[[str], bool] | None = None) -> AgentResult:
        """Execute the bounded inspect-edit-verify loop against repo_root."""
        cfg, started_at, start_mono = self.config, datetime.now(UTC).isoformat(), time.monotonic()
        box = Toolbox(
            self.repo_root, timeout_seconds=cfg.timeout_seconds,
            max_output_chars=cfg.max_output_chars, python_executable=cfg.python_executable,
        )
        steps: list[TraceStep] = []
        total_tokens = blocked = steps_used = 0

        def finish(passed: bool, status: str, applied: bool, diff: str) -> AgentResult:
            trace = RunTrace(
                str(self.repo_root), self.llm.model_name, status, started_at,
                time.monotonic() - start_mono, steps_used, cfg.max_steps,
                total_tokens, blocked, applied, diff, steps,
            )
            return AgentResult(passed, status, diff, applied, trace)

        try:
            baseline = box.run_tests(cfg.test_target)
            b_out = "passed" if baseline.passed else "failed"
            steps.append(TraceStep(
                0, "baseline_test", b_out, f"Baseline pytest {b_out} (exit={baseline.exit_code})",
                duration_seconds=baseline.duration_seconds,
            ))
            if baseline.passed:
                return finish(True, "already_passing", False, "")

            files = "\n".join(box.list_files()) or "(no files)"
            prompt = (
                f"Repository files:\n{files}\n\nBaseline pytest failure:\n{_fmt_test(baseline)}"
            )
            schema_chars = len(json.dumps(TOOL_DEFINITIONS))
            token_budget = (
                cfg.max_tokens
                if cfg.max_tokens is not None
                else compute_auto_token_budget(
                    len(_SYSTEM_PROMPT) + len(prompt), schema_chars, cfg.max_steps
                )
            )
            messages = [Message("system", _SYSTEM_PROMPT), Message("user", prompt)]
            end_status = "budget_exhausted"
            for step in range(1, cfg.max_steps + 1):
                if total_tokens >= token_budget:
                    end_status = "token_budget_exhausted"
                    break
                response = self.llm.generate(messages, TOOL_DEFINITIONS)
                turn_tokens = response.usage.effective_total
                total_tokens, steps_used = total_tokens + turn_tokens, step
                messages.append(Message("assistant", response.text, tool_calls=response.tool_calls))
                if not response.tool_calls:
                    steps.append(TraceStep(step, "assistant_message", "ok",
                                           response.text or "(empty response)", tokens=turn_tokens))
                    messages.append(Message("user", _NUDGE))
                    continue
                for idx, call in enumerate(response.tool_calls):
                    tool_msg, was_blocked, won = self._run_tool(
                        box, call, step, turn_tokens if idx == 0 else 0, steps
                    )
                    blocked += int(was_blocked)
                    messages.append(tool_msg)
                    if won:
                        patch_diff = box.get_diff()
                        if not patch_diff:
                            box.rollback_all()
                            return finish(True, "passed", False, "")
                        should_keep = cfg.keep_changes and (
                            confirm_apply(patch_diff) if confirm_apply is not None else True
                        )
                        if not should_keep:
                            restored = box.rollback_all()
                            msg = (
                                f"Dry-run rollback restored {len(restored)} file(s)"
                                if not cfg.keep_changes
                                else f"User declined patch; restored {len(restored)} file(s)"
                            )
                            steps.append(TraceStep(step, "rollback", "rolled_back", msg))
                            return finish(True, "passed", False, patch_diff)
                        return finish(True, "passed", True, patch_diff)

            candidate_diff = box.get_diff()
            if restored := box.rollback_all():
                msg = f"Restored {len(restored)} file(s) to baseline"
                steps.append(TraceStep(steps_used, "rollback", "rolled_back", msg))
            return finish(False, end_status, False, candidate_diff)
        except BaseException:
            box.rollback_all()
            raise
