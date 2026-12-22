"""Offline unit tests for patchanvil.llm."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from patchanvil.llm import (
    GeminiClient,
    LLMError,
    LLMResponse,
    Message,
    MockLLMClient,
    TokenUsage,
    ToolCall,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_token_usage_effective_total() -> None:
    assert TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=0).effective_total == 15
    assert TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=20).effective_total == 20


def test_mock_llm_client_scripted_history_and_exhaustion() -> None:
    r1 = LLMResponse(text="step 1", usage=TokenUsage(total_tokens=12))
    r2 = LLMResponse(tool_calls=(ToolCall("list_files", {}),))
    client = MockLLMClient([r1, r2], model_name="fake-model")

    msgs = [Message(role="user", content="fix bug")]
    assert client.generate(msgs, []) == r1
    msgs.append(Message(role="assistant", content="step 1"))
    assert client.generate(msgs, []) == r2
    assert len(client.history) == 2
    assert len(client.history[0]) == 1

    with pytest.raises(LLMError, match="ran out of scripted responses"):
        client.generate(msgs, [])


def test_mock_llm_client_callable() -> None:
    client = MockLLMClient(
        lambda msgs, tools: LLMResponse(text=f"{len(msgs)} msgs, {len(tools)} tools")
    )
    resp = client.generate([Message("user", "hi")], [{"name": "list_files"}])
    assert resp.text == "1 msgs, 1 tools"


def test_gemini_client_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient()


def test_gemini_client_request_and_response_parsing() -> None:
    captured: dict[str, Any] = {}
    secret = "test-secret-key-xyz"

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Checking calc.py"},
                                {
                                    "functionCall": {
                                        "name": "read_file",
                                        "args": {"path": "src/calc.py"},
                                    }
                                },
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 55,
                },
            }
        )

    client = GeminiClient(
        api_key=secret, model_name="gemini-2.5-flash", timeout_seconds=12.5, opener=fake_opener
    )
    messages = [
        Message(role="system", content="You are patchanvil."),
        Message(role="user", content="Tests failed."),
        Message(
            role="assistant",
            content="Listing files",
            tool_calls=(ToolCall("list_files", {}), ToolCall("search_code", {"query": "add"})),
        ),
        Message(role="tool", tool_name="list_files", content="src/calc.py"),
        Message(role="tool", tool_name="search_code", content="src/calc.py:1: def add"),
    ]
    tools = [{"name": "read_file", "description": "Read", "parameters": {"type": "object"}}]
    resp = client.generate(messages, tools)

    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert secret not in captured["url"]
    assert captured["headers"]["X-goog-api-key"] == secret
    assert captured["timeout"] == 12.5

    payload = captured["body"]
    assert payload["systemInstruction"] == {"parts": [{"text": "You are patchanvil."}]}
    assert payload["tools"] == [{"functionDeclarations": tools}]
    assert payload["contents"][0] == {"role": "user", "parts": [{"text": "Tests failed."}]}
    assert payload["contents"][1]["role"] == "model"
    assert payload["contents"][1]["parts"][1] == {
        "functionCall": {"name": "list_files", "args": {}}
    }
    assert payload["contents"][2]["role"] == "user"
    assert len(payload["contents"][2]["parts"]) == 2
    assert payload["contents"][2]["parts"][0] == {
        "functionResponse": {"name": "list_files", "response": {"output": "src/calc.py"}}
    }

    assert resp.text == "Checking calc.py"
    assert resp.tool_calls == (ToolCall(name="read_file", arguments={"path": "src/calc.py"}),)
    assert resp.usage == TokenUsage(prompt_tokens=40, completion_tokens=15, total_tokens=55)


def test_gemini_client_http_error_redacts_key() -> None:
    secret = "super-secret-token"

    def failing_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        raise urllib.error.HTTPError(
            req.full_url,
            403,
            "Forbidden",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(f"Invalid key {secret}".encode()),
        )

    client = GeminiClient(api_key=secret, opener=failing_opener)
    with pytest.raises(LLMError) as exc_info:
        client.generate([Message("user", "hi")], [])
    assert "HTTP 403" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_gemini_client_bad_json_and_network_error() -> None:
    class _RawResp:
        def read(self) -> bytes:
            return b"not-json"

        def __enter__(self) -> _RawResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    client = GeminiClient(api_key="k", opener=lambda req, timeout: _RawResp())
    with pytest.raises(LLMError, match="malformed JSON"):
        client.generate([Message("user", "hi")], [])

    def net_fail(req: urllib.request.Request, timeout: float) -> Any:
        raise urllib.error.URLError("connection refused")

    net_client = GeminiClient(api_key="k", opener=net_fail)
    with pytest.raises(LLMError, match="request failed"):
        net_client.generate([Message("user", "hi")], [])
