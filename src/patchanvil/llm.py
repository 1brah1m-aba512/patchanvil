"""Pure-stdlib LLM client protocol, mock client, and Gemini REST adapter."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def effective_total(self) -> int:
        return self.total_tokens or (self.prompt_tokens + self.completion_tokens)


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str = ""


@dataclass(frozen=True)
class LLMResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns an invalid payload."""


class LLMClient(Protocol):
    model_name: str

    def generate(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse: ...


class MockLLMClient:
    """Deterministic LLM double driven by scripted responses or a callback."""

    def __init__(
        self,
        responses: (
            Sequence[LLMResponse]
            | Callable[[Sequence[Message], Sequence[dict[str, Any]]], LLMResponse]
        ),
        model_name: str = "mock-llm",
    ) -> None:
        self.model_name, self._responses, self._index = model_name, responses, 0
        self.history: list[list[Message]] = []

    def generate(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        recorded = list(messages)
        self.history.append(recorded)
        if callable(self._responses):
            return self._responses(recorded, tools)
        if self._index >= len(self._responses):
            raise LLMError("MockLLMClient ran out of scripted responses")
        response = self._responses[self._index]
        self._index += 1
        return response


def _build_gemini_payload(
    messages: Sequence[Message], tools: Sequence[dict[str, Any]], temperature: float
) -> dict[str, Any]:
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system" and msg.content:
            system_parts.append({"text": msg.content})
        elif msg.role == "user":
            contents.append({"role": "user", "parts": [{"text": msg.content}]})
        elif msg.role == "assistant":
            parts: list[dict[str, Any]] = [{"text": msg.content}] if msg.content else []
            parts.extend(
                {"functionCall": {"name": tc.name, "args": tc.arguments}} for tc in msg.tool_calls
            )
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif msg.role == "tool":
            part = {
                "functionResponse": {"name": msg.tool_name, "response": {"output": msg.content}}
            }
            if contents and contents[-1]["role"] == "user" and all(
                "functionResponse" in p for p in contents[-1]["parts"]
            ):
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    if tools:
        payload["tools"] = [{"functionDeclarations": list(tools)}]
    return payload


def _parse_gemini_response(data: Any) -> LLMResponse:
    candidates = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise LLMError("Gemini API returned no candidates")
    content = candidates[0].get("content")
    parts = content.get("parts", []) if isinstance(content, dict) else []
    if not isinstance(parts, list):
        raise LLMError("Gemini API candidate content parts must be a list")
    texts: list[str] = []
    calls: list[ToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            texts.append(part["text"])
        if "functionCall" in part:
            fc = part["functionCall"]
            if not isinstance(fc, dict) or not isinstance(fc.get("name"), str):
                raise LLMError("Gemini API returned malformed functionCall")
            args = fc.get("args", {})
            if not isinstance(args, dict):
                raise LLMError("Gemini API functionCall args must be a JSON object")
            calls.append(ToolCall(fc["name"], args, str(fc.get("id", ""))))
    meta = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    usage = TokenUsage(
        int(meta.get("promptTokenCount") or 0),
        int(meta.get("candidatesTokenCount") or 0),
        int(meta.get("totalTokenCount") or 0),
    )
    return LLMResponse("\n".join(texts), tuple(calls), usage)


class GeminiClient:
    """Minimal Gemini REST client implemented with urllib.request and json."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-2.5-flash",
        *,
        timeout_seconds: float = 30.0,
        temperature: float = 0.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        resolved = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not resolved:
            raise LLMError("Missing Gemini API key: pass api_key or set GEMINI_API_KEY")
        self.api_key, self.model_name = resolved, model_name
        self.timeout_seconds, self.temperature = timeout_seconds, temperature
        self._opener = opener or urllib.request.urlopen

    def generate(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        model = urllib.parse.quote(self.model_name, safe="-_.")
        url = f"{_GEMINI_BASE_URL}/{model}:generateContent"
        body = json.dumps(_build_gemini_payload(messages, tools, self.temperature)).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        try:
            with self._opener(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(
                f"Gemini API HTTP {exc.code}: {detail.replace(self.api_key, '[REDACTED]')}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(
                f"Gemini API request failed: {str(exc).replace(self.api_key, '[REDACTED]')}"
            ) from exc
        try:
            return _parse_gemini_response(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise LLMError(f"Gemini API returned malformed JSON: {exc}") from exc
