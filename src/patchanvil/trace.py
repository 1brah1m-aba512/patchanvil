"""Structured run trace models with JSON and Markdown export."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class TraceStep:
    """Single recorded event in an agent execution trace."""

    step: int
    action: str
    outcome: str
    summary: str
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    tokens: int = 0


def _diff_fence(diff_text: str) -> str:
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", diff_text)), default=0)
    return "`" * max(3, longest + 1)


@dataclass
class RunTrace:
    """Complete execution trace for a single BugFixerAgent run."""

    repo_root: str
    model: str
    status: str
    started_at: str
    duration_seconds: float
    steps_used: int
    max_steps: int
    total_tokens: int
    blocked_edits: int
    applied: bool
    patch_diff: str
    steps: list[TraceStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the trace and all nested steps to a JSON-serializable dict."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the trace as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary report of the run trace."""
        lines = [
            "# patchanvil Run Trace",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Status | `{self.status}` |",
            f"| Model | `{self.model}` |",
            f"| Repo | `{self.repo_root}` |",
            f"| Started | `{self.started_at}` |",
            f"| Duration | {self.duration_seconds:.2f}s |",
            f"| Steps | {self.steps_used}/{self.max_steps} |",
            f"| Tokens | {self.total_tokens} |",
            f"| Blocked Edits | {self.blocked_edits} |",
            f"| Applied | {self.applied} |",
            "",
            "## Steps",
            "",
        ]
        if not self.steps:
            lines.append("_No steps recorded._")
        else:
            for item in self.steps:
                label = f"{item.action} ({item.tool_name})" if item.tool_name else item.action
                summary = " ".join(item.summary.splitlines())
                meta = f"{item.duration_seconds:.2f}s"
                if item.tokens:
                    meta = f"{item.tokens} tok, {meta}"
                lines.append(
                    f"- Step {item.step} | `{label}` | **{item.outcome}** | {meta} — {summary}"
                )
        if self.patch_diff.strip():
            fence = _diff_fence(self.patch_diff)
            lines.extend(["", "## Patch Diff", "", f"{fence}diff", self.patch_diff.rstrip(), fence])
        return "\n".join(lines) + "\n"

    def write(self, output_dir: Path, run_id: str | None = None) -> tuple[Path, Path]:
        """Write JSON and Markdown trace files into output_dir and return their paths."""
        stem = run_id or datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
        if not _SAFE_RUN_ID.fullmatch(stem) or stem in {".", ".."}:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{stem}.json"
        md_path = output_dir / f"{stem}.md"
        json_path.write_text(self.to_json() + "\n", encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
