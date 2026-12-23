"""Command-line interface for patchanvil."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from patchanvil.agent import AgentConfig, BugFixerAgent
from patchanvil.llm import LLMError, create_llm_client
from patchanvil.trace import RunTrace, TraceStep

_REQUIRED_TRACE_KEYS = frozenset({
    "repo_root",
    "model",
    "status",
    "started_at",
    "duration_seconds",
    "steps_used",
    "max_steps",
    "total_tokens",
    "blocked_edits",
    "applied",
    "patch_diff",
    "steps",
})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_max_tokens(raw: str) -> int | None:
    text = raw.strip().lower()
    if text == "auto":
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError("max_tokens must be 'auto' or an integer >= 1") from exc
    if value < 1:
        raise ValueError("max_tokens must be 'auto' or an integer >= 1")
    return value


def _load_trace(path: Path) -> tuple[RunTrace, str]:
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict) or not _REQUIRED_TRACE_KEYS.issubset(data):
        raise ValueError(f"Invalid trace schema in {path}")
    for key in ("repo_root", "model", "status", "started_at", "patch_diff"):
        if not isinstance(data[key], str):
            raise ValueError(f"Trace field {key!r} must be a string")
    for key in ("steps_used", "max_steps", "total_tokens", "blocked_edits"):
        if not _is_int(data[key]):
            raise ValueError(f"Trace field {key!r} must be an integer")
    if not _is_num(data["duration_seconds"]):
        raise ValueError("Trace field 'duration_seconds' must be numeric")
    if not isinstance(data["applied"], bool) or not isinstance(data["steps"], list):
        raise ValueError("Trace fields 'applied' and 'steps' have invalid types")

    steps: list[TraceStep] = []
    for item in data["steps"]:
        if not isinstance(item, dict):
            raise ValueError("Trace step entry must be an object")
        if not _is_int(item.get("step")):
            raise ValueError("Trace step 'step' must be an integer")
        for key in ("action", "outcome", "summary"):
            if not isinstance(item.get(key), str):
                raise ValueError(f"Trace step {key!r} must be a string")
        tool_name = item.get("tool_name")
        if tool_name is not None and not isinstance(tool_name, str):
            raise ValueError("Trace step 'tool_name' must be a string or null")
        arguments = item.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("Trace step 'arguments' must be an object")
        duration = item.get("duration_seconds", 0.0)
        tokens = item.get("tokens", 0)
        if not _is_num(duration) or not _is_int(tokens):
            raise ValueError("Trace step duration/tokens have invalid types")
        steps.append(
            TraceStep(
                step=item["step"],
                action=item["action"],
                outcome=item["outcome"],
                summary=item["summary"],
                tool_name=tool_name,
                arguments=arguments,
                duration_seconds=float(duration),
                tokens=tokens,
            )
        )

    trace = RunTrace(
        repo_root=data["repo_root"],
        model=data["model"],
        status=data["status"],
        started_at=data["started_at"],
        duration_seconds=float(data["duration_seconds"]),
        steps_used=data["steps_used"],
        max_steps=data["max_steps"],
        total_tokens=data["total_tokens"],
        blocked_edits=data["blocked_edits"],
        applied=data["applied"],
        patch_diff=data["patch_diff"],
        steps=steps,
    )
    return trace, raw_text


def _prompt_apply(diff_text: str) -> bool:
    if diff_text.strip():
        print("\nVerified patch diff:")
        print(diff_text.rstrip())
    if not sys.stdin.isatty():
        print("Non-interactive stdin detected; rolling back verified patch.", file=sys.stderr)
        return False
    try:
        answer = input("Apply verified patch? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


def _cmd_fix(args: argparse.Namespace) -> int:
    repo_root = args.repo_path.resolve()
    if not repo_root.is_dir():
        print(f"Error: repository directory not found: {args.repo_path}", file=sys.stderr)
        return 2
    try:
        max_tokens = _parse_max_tokens(args.max_tokens)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.max_steps < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        print(
            "Error: --max-steps must be >= 1 and --timeout must be a finite number > 0.",
            file=sys.stderr,
        )
        return 2

    keep_changes = not args.dry_run
    interactive = keep_changes and not args.yes
    prompted_diff = False

    def confirm_apply(diff_text: str) -> bool:
        nonlocal prompted_diff
        prompted_diff = True
        return _prompt_apply(diff_text)

    try:
        llm = create_llm_client(
            args.provider,
            model=args.model,
            base_url=args.base_url,
            timeout_seconds=max(args.timeout, 60.0),
        )
        cfg = AgentConfig(
            max_steps=args.max_steps,
            max_tokens=max_tokens,
            timeout_seconds=args.timeout,
            test_target=args.test_target,
            keep_changes=keep_changes,
            python_executable=args.python,
        )
        result = BugFixerAgent(repo_root, llm, cfg).run(
            confirm_apply=confirm_apply if interactive else None
        )
    except (LLMError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    trace_paths: tuple[Path, Path] | None = None
    if not args.no_trace:
        trace_dir = (
            args.trace_dir if args.trace_dir is not None else repo_root / ".patchanvil" / "traces"
        )
        try:
            trace_paths = result.trace.write(trace_dir)
        except OSError as exc:
            print(f"Error: failed to write trace: {exc}", file=sys.stderr)
            return 2

    print(
        f"Status: {result.status} ({'passed' if result.passed else 'failed'}) | "
        f"Model: {result.trace.model}"
    )
    print(
        f"Steps: {result.trace.steps_used}/{result.trace.max_steps} | "
        f"Tokens: {result.trace.total_tokens} | "
        f"Blocked edits: {result.trace.blocked_edits} | "
        f"Changes: {'applied' if result.applied else 'rolled back'}"
    )
    if trace_paths is not None:
        print(f"Trace: {trace_paths[0]} | {trace_paths[1]}")
    if result.patch_diff.strip() and not prompted_diff:
        label = "Patch diff:" if result.applied else "Diff (not applied):"
        print(f"\n{label}\n{result.patch_diff.rstrip()}")
    return 0 if result.passed else 1


def _load_eval_benchmark() -> Any:
    candidates = (
        Path(__file__).resolve().parents[2] / "evals" / "benchmark.py",
        Path(__file__).resolve().parent / "_evals" / "benchmark.py",
    )
    for path in candidates:
        if not path.is_file():
            continue
        mod_name = "patchanvil._eval_benchmark"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        return module
    raise ImportError("Unable to locate evals/benchmark.py or packaged _evals/benchmark.py")


def _cmd_eval(eval_argv: Sequence[str]) -> int:
    try:
        benchmark = _load_eval_benchmark()
    except ImportError as exc:
        print(f"Error: unable to import evals.benchmark: {exc}", file=sys.stderr)
        return 2
    return int(benchmark.main(eval_argv))


def _cmd_trace(args: argparse.Namespace) -> int:
    target: Path = args.path
    if not target.exists():
        print(f"Error: trace path not found: {target}", file=sys.stderr)
        return 1

    if target.is_dir():
        files = sorted(
            (p for p in target.glob("*.json") if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        if not files:
            print(f"No trace files found in {target}.")
            return 0
        print("STATUS | MODEL | STEPS | TOKENS | PATH")
        for path in files:
            try:
                trace, _ = _load_trace(path)
                steps_label = f"{trace.steps_used}/{trace.max_steps}"
                print(f"{trace.status} | {trace.model} | {steps_label} | "
                      f"{trace.total_tokens} | {path}")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                print(f"invalid | - | - | - | {path}")
        return 0

    try:
        trace, raw_text = _load_trace(target)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: invalid trace file {target}: {exc}", file=sys.stderr)
        return 1

    if args.raw:
        print(raw_text, end="" if raw_text.endswith("\n") else "\n")
    elif args.diff_only:
        if trace.patch_diff:
            print(
                trace.patch_diff,
                end="" if trace.patch_diff.endswith("\n") else "\n",
            )
    else:
        print(trace.to_markdown(), end="")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patchanvil",
        description="Test-driven bug-fixing CLI agent in pure Python.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fix = sub.add_parser("fix", help="Run the guarded bug-fixing agent on a repository.")
    fix.add_argument("repo_path", type=Path, help="Path to the target repository.")
    fix.add_argument(
        "--provider", choices=("gemini", "openrouter", "ollama"), default="gemini"
    )
    fix.add_argument("--model", default=None, help="Model override (uses provider default).")
    fix.add_argument("--base-url", default=None, help="Endpoint override for openrouter/ollama.")
    fix.add_argument("--test-target", default=None, help="Optional pytest path or nodeid.")
    fix.add_argument("--max-steps", type=int, default=8)
    fix.add_argument(
        "--max-tokens",
        default="auto",
        help="Token budget ('auto' or positive integer).",
    )
    fix.add_argument("--timeout", type=float, default=15.0)
    fix.add_argument("--python", default=None, help="Python executable for target pytest runs.")
    mode_group = fix.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run", action="store_true", help="Verify fix, show diff, roll back."
    )
    mode_group.add_argument(
        "-y", "--yes", action="store_true", help="Keep verified patch without prompt."
    )
    fix.add_argument("--trace-dir", type=Path, default=None, help="Trace output directory.")
    fix.add_argument("--no-trace", action="store_true", help="Disable writing JSON/MD traces.")
    fix.set_defaults(handler=_cmd_fix)

    sub.add_parser(
        "eval",
        help="Run the Single-Shot vs Agent benchmark suite (see: patchanvil eval --help).",
        add_help=False,
    )

    trace = sub.add_parser("trace", help="List saved traces or render a trace JSON file.")
    trace.add_argument("path", type=Path, help="Path to a trace directory or .json file.")
    mode = trace.add_mutually_exclusive_group()
    mode.add_argument("--diff-only", action="store_true", help="Print only the unified diff.")
    mode.add_argument("--raw", action="store_true", help="Print raw JSON contents.")
    trace.set_defaults(handler=_cmd_trace)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "eval":
        return _cmd_eval(raw_argv[1:])
    args = _build_parser().parse_args(raw_argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
