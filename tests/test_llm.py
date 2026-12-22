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
    OpenAICompatibleClient,
    TokenUsage,
    ToolCall,
    create_llm_client,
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


def test_openai_compatible_request_and_tool_calls_parsing() -> None:
    captured: dict[str, Any] = {}
    secret = "or-secret-key-999"

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Inspecting module",
                            "tool_calls": [
                                {
                                    "id": "call_99",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "src/app.py"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                },
            }
        )

    client = OpenAICompatibleClient(
        model_name="google/gemini-2.5-flash",
        base_url="https://openrouter.ai/api/v1/chat/completions",
        api_key=secret,
        timeout_seconds=18.0,
        extra_headers={"X-Title": "patchanvil"},
        opener=fake_opener,
    )
    messages = [
        Message(role="system", content="You are patchanvil."),
        Message(role="user", content="Tests failed."),
        Message(
            role="assistant",
            content="",
            tool_calls=(ToolCall("list_files", {"subpath": "src"}, call_id="call_1"),),
        ),
        Message(role="tool", tool_name="list_files", tool_call_id="call_1", content="src/app.py"),
    ]
    tools = [{"name": "read_file", "description": "Read", "parameters": {"type": "object"}}]
    resp = client.generate(messages, tools)

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["Authorization"] == f"Bearer {secret}"
    assert captured["headers"]["X-title"] == "patchanvil"
    assert captured["timeout"] == 18.0

    payload = captured["body"]
    assert payload["model"] == "google/gemini-2.5-flash"
    assert payload["tools"] == [{"type": "function", "function": tools[0]}]
    assert payload["messages"][0] == {"role": "system", "content": "You are patchanvil."}
    assert payload["messages"][2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": '{"subpath": "src"}'},
            }
        ],
    }
    assert payload["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "list_files",
        "content": "src/app.py",
    }

    assert resp.text == "Inspecting module"
    assert resp.tool_calls == (
        ToolCall(name="read_file", arguments={"path": "src/app.py"}, call_id="call_99"),
    )
    assert resp.usage == TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)


def test_openai_compatible_ollama_no_auth_header_and_synthesized_call_ids() -> None:
    captured: dict[str, Any] = {}

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        return _FakeHTTPResponse({"choices": [{"message": {"content": None, "tool_calls": []}}]})

    client = OpenAICompatibleClient(
        model_name="qwen2.5-coder:7b",
        base_url="http://localhost:11434/v1/chat/completions",
        opener=fake_opener,
    )
    resp = client.generate(
        [
            Message("assistant", tool_calls=(ToolCall("list_files", {}),)),
            Message("tool", "src/a.py", tool_name="list_files"),
        ],
        [],
    )
    assert "authorization" not in captured["headers"]
    assert captured["body"]["messages"][0]["tool_calls"][0]["id"] == "call_1"
    assert captured["body"]["messages"][1]["tool_call_id"] == "call_1"
    assert resp.text == ""
    assert resp.tool_calls == ()


def test_openai_compatible_malformed_tool_json_and_http_error_redaction() -> None:
    secret = "super-secret-or-key"

    def bad_tool_args(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "read_file", "arguments": "{bad"}}
                            ]
                        }
                    }
                ]
            }
        )

    bad_client = OpenAICompatibleClient(
        "m", "http://example.invalid/v1/chat/completions", opener=bad_tool_args
    )
    with pytest.raises(LLMError, match="invalid tool arguments JSON"):
        bad_client.generate([Message("user", "hi")], [])

    def failing_http(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(f"Bad bearer token {secret}".encode()),
        )

    auth_client = OpenAICompatibleClient(
        "m", "http://example.invalid/v1/chat/completions", api_key=secret, opener=failing_http
    )
    with pytest.raises(LLMError) as exc_info:
        auth_client.generate([Message("user", "hi")], [])
    assert "HTTP 401" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    def net_fail(req: urllib.request.Request, timeout: float) -> Any:
        raise urllib.error.URLError(f"boom {secret}")

    net_client = OpenAICompatibleClient(
        "m", "http://example.invalid/v1/chat/completions", api_key=secret, opener=net_fail
    )
    with pytest.raises(LLMError) as net_exc:
        net_client.generate([Message("user", "hi")], [])
    assert secret not in str(net_exc.value)
    assert "[REDACTED]" in str(net_exc.value)


def test_create_llm_client_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    gemini = create_llm_client("gemini")
    assert isinstance(gemini, GeminiClient)
    assert gemini.model_name == "gemini-3.5-flash-lite"

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        create_llm_client("openrouter")

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    openrouter = create_llm_client("openrouter")
    assert isinstance(openrouter, OpenAICompatibleClient)
    assert openrouter.model_name == "google/gemini-2.5-flash"
    assert openrouter.base_url == "https://openrouter.ai/api/v1/chat/completions"
    assert openrouter.api_key == "or-key"

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    ollama = create_llm_client("ollama")
    assert isinstance(ollama, OpenAICompatibleClient)
    assert ollama.model_name == "qwen2.5-coder:7b"
    assert ollama.base_url == "http://localhost:11434/v1/chat/completions"
    assert ollama.api_key is None

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/v1/chat/completions")
    ollama_custom = create_llm_client("ollama", model="llama3.2")
    assert isinstance(ollama_custom, OpenAICompatibleClient)
    assert ollama_custom.model_name == "llama3.2"
    assert ollama_custom.base_url == "http://127.0.0.1:11435/v1/chat/completions"

    with pytest.raises(LLMError, match="Unknown LLM provider"):
        create_llm_client("unknown-provider")


def test_default_opener_blocks_302_redirect_and_file_scheme() -> None:
    import http.server
    import threading

    steal_hits: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/steal")
                self.end_headers()
                return
            steal_hits.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleClient(
            model_name="m",
            base_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            api_key="super-secret-redirect-key",
            max_retries=2,
        )
        with pytest.raises(LLMError, match="HTTP 302"):
            client.generate([Message("user", "hi")], [])
        assert steal_hits == []
    finally:
        server.shutdown()
        server.server_close()

    with pytest.raises(LLMError, match="scheme"):
        OpenAICompatibleClient("m", "file:///etc/passwd")


def test_redaction_boundary_url_encoded_userinfo_headers_cause_and_repr() -> None:
    import urllib.parse

    secret = "sk/test+secret=token!"
    encoded = urllib.parse.quote(secret, safe="")
    plus_encoded = urllib.parse.quote_plus(secret)
    header_secret = "hdr-secret-999"

    def boundary_fail(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        body = (
            "x" * 490
            + secret
            + f" enc={encoded} plus={plus_encoded} hdr={header_secret}"
            + " url=https://alice:pw99@example.com/api"
        )
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "Bad Request",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(body.encode("utf-8")),
        )

    client = OpenAICompatibleClient(
        "m",
        "https://alice:pw99@example.com/v1",
        api_key=secret,
        extra_headers={"X-Api-Key": header_secret},
        opener=boundary_fail,
    )
    with pytest.raises(LLMError) as exc_info:
        client.generate([Message("user", "hi")], [])
    msg = str(exc_info.value)
    assert exc_info.value.__cause__ is None
    for leak in (secret, encoded, plus_encoded, header_secret, "pw99", "sk/test"):
        assert leak not in msg
    assert "[REDACTED]" in msg

    rep = repr(client)
    assert secret not in rep
    assert "pw99" not in rep
    assert "[REDACTED]" in rep

    gem = GeminiClient(api_key=secret)
    assert secret not in repr(gem)
    assert "[REDACTED]" in repr(gem)


def test_gemini_thought_skip_signature_echo_empty_turn_and_null_args() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        captured_payloads.append(json.loads((req.data or b"").decode("utf-8")))
        return _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "secret reasoning", "thought": True},
                                {"text": "Visible answer"},
                                {
                                    "functionCall": {
                                        "name": "list_files",
                                        "args": None,
                                        "id": None,
                                    },
                                    "thoughtSignature": "sig-abc-123",
                                },
                            ]
                        }
                    }
                ]
            }
        )

    client = GeminiClient(api_key="g-key", opener=fake_opener)
    first = client.generate(
        [Message("user", "go"), Message("assistant", "")],
        [],
    )
    assert first.text == "Visible answer"
    assert first.tool_calls == (
        ToolCall("list_files", {}, call_id="", thought_signature="sig-abc-123"),
    )
    # Empty assistant turn preserved to maintain role alternation
    assert captured_payloads[0]["contents"][1] == {"role": "model", "parts": [{"text": "(empty)"}]}

    client.generate(
        [
            Message("user", "go"),
            Message("assistant", "", tool_calls=first.tool_calls),
            Message("tool", "ok", tool_name="list_files"),
        ],
        [],
    )
    assert captured_payloads[1]["contents"][1]["parts"][0] == {
        "functionCall": {"name": "list_files", "args": {}},
        "thoughtSignature": "sig-abc-123",
    }

    # Also verify OpenAI-compatible JSON null arguments and id
    oa = OpenAICompatibleClient(
        "m",
        "http://example.invalid/v1",
        opener=lambda req, timeout: _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": None, "function": {"name": "list_files", "arguments": None}}
                            ]
                        }
                    }
                ]
            }
        ),
    )
    oa_resp = oa.generate([Message("user", "hi")], [])
    assert oa_resp.tool_calls == (ToolCall("list_files", {}, call_id=""),)


def test_retry_429_with_retry_after_and_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_opener(req: urllib.request.Request, timeout: float) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                hdrs={"Retry-After": "3"},  # type: ignore[arg-type]
                fp=io.BytesIO(b"rate limited"),
            )
        if attempts == 2:
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Unavailable",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b"try again"),
            )
        return _FakeHTTPResponse(
            {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        )

    client = GeminiClient(api_key="g-key", opener=flaky_opener, max_retries=3, sleep=sleeps.append)
    resp = client.generate([Message("user", "hi")], [])
    assert resp.text == "ok"
    assert attempts == 3
    assert sleeps == [3.0, 2.0]


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/v1", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"),
        ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/chat/completions"),
        (
            "http://127.0.0.1:8080/chat/completions/",
            "http://127.0.0.1:8080/chat/completions",
        ),
    ],
)
def test_openai_base_url_normalization(raw_url: str, expected: str) -> None:
    client = OpenAICompatibleClient("m", raw_url)
    assert client.base_url == expected
