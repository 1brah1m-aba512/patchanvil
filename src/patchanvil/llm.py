"""Pure-stdlib LLM client protocol, mock client, and Gemini/OpenAI-compatible adapters."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_OLLAMA_BASE_URL = "http://localhost:11434/v1/chat/completions"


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
    tool_call_id: str = ""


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


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_seconds: float,
    opener: Callable[..., Any],
    secret: str | None,
    label: str,
) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with opener(req, timeout=timeout_seconds) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"{label} HTTP {exc.code}: {_redact(detail, secret)}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"{label} request failed: {_redact(str(exc), secret)}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise LLMError(f"{label} returned malformed JSON: {exc}") from exc


def _build_openai_payload(
    messages: Sequence[Message], tools: Sequence[dict[str, Any]], model_name: str, temp: float
) -> dict[str, Any]:
    wire: list[dict[str, Any]] = []
    pending_ids: dict[str, deque[str]] = defaultdict(deque)
    next_id = 1
    for msg in messages:
        if msg.role in {"system", "user"}:
            wire.append({"role": msg.role, "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                if not msg.content:
                    entry["content"] = None
                encoded_calls: list[dict[str, Any]] = []
                for tc in msg.tool_calls:
                    cid = tc.call_id or f"call_{next_id}"
                    next_id += 1
                    pending_ids[tc.name].append(cid)
                    encoded_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    })
                entry["tool_calls"] = encoded_calls
            wire.append(entry)
        elif msg.role == "tool":
            if msg.tool_call_id:
                cid = msg.tool_call_id
                if cid in pending_ids[msg.tool_name]:
                    pending_ids[msg.tool_name].remove(cid)
            elif pending_ids[msg.tool_name]:
                cid = pending_ids[msg.tool_name].popleft()
            else:
                cid = f"call_{next_id}"
                next_id += 1
            wire.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": msg.tool_name,
                "content": msg.content,
            })

    payload: dict[str, Any] = {"model": model_name, "messages": wire, "temperature": temp}
    if tools:
        payload["tools"] = [{"type": "function", "function": dict(t)} for t in tools]
    return payload


def _parse_openai_response(data: Any) -> LLMResponse:
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMError("OpenAI-compatible API returned no choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise LLMError("OpenAI-compatible API choice missing message object")
    raw_content = message.get("content")
    if raw_content is None:
        text = ""
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        raise LLMError("OpenAI-compatible API message content must be a string or null")

    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise LLMError("OpenAI-compatible API tool_calls must be a list")
    calls: list[ToolCall] = []
    for item in raw_calls:
        fn = item.get("function") if isinstance(item, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise LLMError("OpenAI-compatible API returned malformed tool call")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                raise LLMError(
                    f"OpenAI-compatible API returned invalid tool arguments JSON: {exc}"
                ) from exc
            if not isinstance(args, dict):
                raise LLMError(
                    "OpenAI-compatible API tool call arguments must be a JSON object"
                )
        else:
            raise LLMError("OpenAI-compatible API tool call arguments must be a JSON object")
        calls.append(ToolCall(fn["name"], args, str(item.get("id", ""))))

    meta = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    usage = TokenUsage(
        int(meta.get("prompt_tokens") or 0),
        int(meta.get("completion_tokens") or 0),
        int(meta.get("total_tokens") or 0),
    )
    return LLMResponse(text, tuple(calls), usage)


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
        payload = _build_gemini_payload(messages, tools, self.temperature)
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        data = _post_json(
            url, payload, headers, timeout_seconds=self.timeout_seconds,
            opener=self._opener, secret=self.api_key, label="Gemini API",
        )
        return _parse_gemini_response(data)


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible /v1/chat/completions client (OpenRouter, Ollama, etc.)."""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        temperature: float = 0.0,
        extra_headers: dict[str, str] | None = None,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not base_url:
            raise LLMError("base_url must be non-empty for OpenAICompatibleClient")
        self.model_name, self.base_url, self.api_key = model_name, base_url, api_key
        self.timeout_seconds, self.temperature = timeout_seconds, temperature
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._opener = opener or urllib.request.urlopen

    def generate(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        payload = _build_openai_payload(messages, tools, self.model_name, self.temperature)
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = _post_json(
            self.base_url, payload, headers, timeout_seconds=self.timeout_seconds,
            opener=self._opener, secret=self.api_key, label="OpenAI-compatible API",
        )
        return _parse_openai_response(data)


def create_llm_client(
    provider: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float = 30.0,
) -> LLMClient:
    """Construct an LLMClient for gemini, openrouter, or ollama."""
    key = provider.strip().lower()
    if key == "gemini":
        return GeminiClient(
            api_key=api_key,
            model_name=model or "gemini-2.5-flash",
            timeout_seconds=timeout_seconds,
        )
    if key == "openrouter":
        resolved_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not resolved_key:
            raise LLMError("Missing OpenRouter API key: pass api_key or set OPENROUTER_API_KEY")
        return OpenAICompatibleClient(
            model_name=model or "google/gemini-2.5-flash",
            base_url=base_url or _OPENROUTER_BASE_URL,
            api_key=resolved_key,
            timeout_seconds=timeout_seconds,
        )
    if key == "ollama":
        resolved_url = base_url or os.environ.get("OLLAMA_BASE_URL") or _OLLAMA_BASE_URL
        return OpenAICompatibleClient(
            model_name=model or "qwen2.5-coder:7b",
            base_url=resolved_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
        )
    raise LLMError(f"Unknown LLM provider: {provider!r} (expected gemini, openrouter, or ollama)")
