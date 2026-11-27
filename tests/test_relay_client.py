from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine

import httpx
import pytest

from src import config, llm_client
from src.models import ModelCompletion

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD", "detail": "high"}}
MESSAGES = [{"role": "system", "content": "Rules"},
            {"role": "user", "content": [{"type": "text", "text": "Read"}, IMAGE]}]
REAL_CLIENT = httpx.AsyncClient


def _sse(*events: dict) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _call(monkeypatch, provider: str, replies: list[httpx.Response],
          model: str = "m") -> tuple[list[httpx.Request], Coroutine]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return replies[len(requests) - 1]

    monkeypatch.setattr(llm_client.httpx, "AsyncClient",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(llm_client, "RELAY_BACKOFF_SECONDS", [0, 0, 0, 0])
    monkeypatch.setenv("CODEX_RELAY_BASE_URL", "https://codex.test/v1/")
    monkeypatch.setenv("GEMINI_RELAY_BASE_URL", "https://gemini.test/v1")
    monkeypatch.setenv("ARIA_RELAY_BASE_URL", "http://aria.test/v1")
    return requests, llm_client.complete_llm(model, MESSAGES, temperature=0.2, api_key="k", provider=provider)


def test_codex_relay_sends_responses_request_and_retries_server_errors(monkeypatch):
    stream = _sse({"type": "response.output_text.delta", "delta": "an"},
                  {"type": "response.output_text.delta", "delta": "swer"},
                  {"type": "response.completed", "response": {"status": "completed", "model": "gpt-snapshot"}})
    requests, call = _call(monkeypatch, "codex-relay", [httpx.Response(502), httpx.Response(200, text=stream)])
    assert asyncio.run(call) == ModelCompletion("answer", "gpt-snapshot")
    assert [str(r.url) for r in requests] == ["https://codex.test/v1/responses"] * 2
    assert requests[1].headers["authorization"] == "Bearer k"
    body = json.loads(requests[1].content)
    # This relay rejects temperature and a string input.
    assert "temperature" not in body and body["stream"] is True and body["store"] is False
    assert body["instructions"] == "Rules"
    assert body["input"] == [{"role": "user", "content": [
        {"type": "input_text", "text": "Read"},
        {"type": "input_image", "image_url": "data:image/png;base64,QUJD", "detail": "high"}]}]


def test_gemini_relay_sends_messages_request_and_rejects_truncation(monkeypatch):
    stream = _sse({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hidden"}},
                  {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "answer"}},
                  {"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
    requests, call = _call(monkeypatch, "gemini-relay", [httpx.Response(200, text=stream)])
    assert asyncio.run(call) == ModelCompletion("answer", "m")
    assert str(requests[0].url) == "https://gemini.test/v1/messages"
    body = json.loads(requests[0].content)
    assert body["system"] == "Rules" and body["temperature"] == 0.2 and body["max_tokens"] >= 1024
    assert body["messages"][0]["content"][1] == {
        "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}

    # Truncated, rejected and unfinished answers are never retried or returned.
    for reply in (httpx.Response(200, text=_sse({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}})),
                  httpx.Response(200, text=_sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "half"}})),
                  httpx.Response(401)):
        requests, call = _call(monkeypatch, "gemini-relay", [reply])
        with pytest.raises(ValueError):
            asyncio.run(call)
        assert len(requests) == 1


def test_stage_model_override_selects_provider_and_requires_its_credentials(monkeypatch):
    monkeypatch.setenv("PAPERS_DEEP_ANALYSIS_MODEL", "codex-relay:gpt-test")
    models = config.load_config()["models"]
    assert (models["deep_analysis"]["provider"], models["deep_analysis"]["model_id"]) == ("codex-relay", "gpt-test")
    assert models["relevance_filter"]["provider"] == "openrouter"

    monkeypatch.setenv("CODEX_RELAY_API_KEY", "k")
    monkeypatch.delenv("CODEX_RELAY_BASE_URL", raising=False)
    with pytest.raises(EnvironmentError):
        config.provider_api_key("codex-relay")
    monkeypatch.setenv("PAPERS_DEEP_ANALYSIS_MODEL", "unknown:gpt-test")
    with pytest.raises(ValueError):
        config.load_config()

    monkeypatch.setenv("PAPERS_DEEP_ANALYSIS_MODEL", "aria-relay:qwen4-max, k3.1-pro")
    assert config.load_config()["models"]["deep_analysis"]["model_id"] == "qwen4-max,k3.1-pro"
    for routes in ("qwen4-max,", "qwen4-max,qwen4-max"):
        monkeypatch.setenv("PAPERS_DEEP_ANALYSIS_MODEL", f"aria-relay:{routes}")
        with pytest.raises(ValueError, match="distinct, non-empty"):
            config.load_config()


def test_aria_uses_routes_in_order_and_preserves_images(monkeypatch):
    routes = "qwen4-max,ustc-deepseek-flash,k3.1-pro,qwen3.8-27b"
    stream = _sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "answer"}},
                  {"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
    responses = [httpx.Response(429),
                 httpx.Response(400, json={"error": {"message": "image input is not supported"}}),
                 httpx.Response(403, json={"error": {"message": "Usage limit reached"}}),
                 httpx.Response(200, text=stream)]
    requests, call = _call(monkeypatch, "aria-relay", responses, routes)
    assert asyncio.run(call) == ModelCompletion("answer", "qwen3.8-27b")
    bodies = [json.loads(request.content) for request in requests]
    assert [body.pop("model") for body in bodies] == routes.split(",")
    assert all(body == bodies[0] for body in bodies)
    assert all(str(r.url) == "http://aria.test/v1/messages" for r in requests)
    assert bodies[0]["messages"][0]["content"][1]["source"]["data"] == "QUJD"

    stream = _sse({"type": "message_start", "message": {"model": "qwen4-max-snapshot"}}) + stream
    requests, call = _call(monkeypatch, "aria-relay", [httpx.Response(200, text=stream)], routes)
    assert asyncio.run(call) == ModelCompletion("answer", "qwen4-max-snapshot")
    assert len(requests) == 1

def test_aria_does_not_reroute_auth_errors_or_unfinished_answers(monkeypatch):
    stream = _sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}})

    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield stream.encode()
            raise httpx.ReadTimeout("Model response interrupted")

    for response in (httpx.Response(401), httpx.Response(403, json={"error": {"message": "Permission denied"}}),
                     httpx.Response(400), httpx.Response(200, text=stream + "data: [DONE]\n\n"),
                     httpx.Response(200, stream=Interrupted())):
        requests, call = _call(monkeypatch, "aria-relay", [response], "qwen4-max,k3.1-pro")
        with pytest.raises(ValueError):
            asyncio.run(call)
        assert len(requests) == 1

    requests, call = _call(monkeypatch, "aria-relay",
                           [httpx.Response(503), httpx.Response(429)], "qwen4-max,k3.1-pro")
    with pytest.raises(ValueError, match="No configured Aria model"):
        asyncio.run(call)
    assert len(requests) == 2
