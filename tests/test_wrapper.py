"""Tests for dvara.wrap with mocked OpenAI / Anthropic clients (no network)."""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic
import openai
import pytest

import dvara
from dvara import storage
from dvara.pricing import calculate_cost

from .conftest import (
    ANTHROPIC_RESPONSE,
    OPENAI_RESPONSE,
    json_handler,
    make_anthropic,
    make_openai,
)

MESSAGES = [{"role": "user", "content": "Say hi"}]


def _only_trace() -> dict[str, Any]:
    traces = storage.query_traces()
    assert len(traces) == 1
    return traces[0]


def _openai_call(client: openai.OpenAI, **kwargs: Any) -> Any:
    return client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, **kwargs)


def _anthropic_call(client: anthropic.Anthropic, **kwargs: Any) -> Any:
    return client.messages.create(
        model="claude-opus-5-5", max_tokens=100, messages=MESSAGES, **kwargs
    )


# --- success paths -------------------------------------------------------------------


def test_wrap_returns_same_client() -> None:
    client = make_openai()
    assert dvara.wrap(client) is client


def test_openai_success() -> None:
    plain = _openai_call(make_openai())
    client = dvara.wrap(make_openai(), metadata={"feature": "chat"})
    resp = _openai_call(client)

    assert type(resp) is type(plain)
    assert resp.choices[0].message.content == "Hello from OpenAI"
    assert resp.model_dump() == plain.model_dump()

    t = _only_trace()
    assert t["provider"] == "openai"
    assert t["model"] == "gpt-4o-mini-2024-07-18"  # actual model from the response
    assert (t["input_tokens"], t["output_tokens"], t["total_tokens"]) == (12, 5, 17)
    assert t["cost_usd"] == pytest.approx(calculate_cost("gpt-4o-mini", 12, 5))
    assert t["latency_ms"] > 0
    assert t["status"] == "success"
    assert t["error_type"] is None
    assert t["metadata"] == {"feature": "chat"}
    assert t["prompt"] is None and t["response"] is None
    assert t["fallback_used"] == 0


def test_anthropic_success() -> None:
    client = dvara.wrap(make_anthropic(), metadata={"user": "u1"})
    resp = _anthropic_call(client)

    assert isinstance(resp, anthropic.types.Message)
    assert resp.content[0].text == "Hello from Claude"

    t = _only_trace()
    assert t["provider"] == "anthropic"
    assert t["model"] == "claude-opus-5-5"
    assert (t["input_tokens"], t["output_tokens"], t["total_tokens"]) == (20, 8, 28)
    assert t["cost_usd"] == pytest.approx((20 * 4.0 + 8 * 20.0) / 1e6)
    assert t["status"] == "success"
    assert t["metadata"] == {"user": "u1"}
    assert t["prompt"] is None and t["response"] is None


def test_openai_log_content() -> None:
    _openai_call(dvara.wrap(make_openai(), log_content=True))
    t = _only_trace()
    assert json.loads(t["prompt"]) == MESSAGES
    assert t["response"] == "Hello from OpenAI"


def test_anthropic_log_content_includes_system() -> None:
    _anthropic_call(dvara.wrap(make_anthropic(), log_content=True), system="Be brief.")
    t = _only_trace()
    assert json.loads(t["prompt"]) == {"system": "Be brief.", "messages": MESSAGES}
    assert t["response"] == "Hello from Claude"


def test_metadata_is_copied() -> None:
    meta = {"k": "v1"}
    client = dvara.wrap(make_openai(), metadata=meta)
    meta["k"] = "v2"
    _openai_call(client)
    assert _only_trace()["metadata"] == {"k": "v1"}


def test_unknown_model_has_null_cost() -> None:
    body = {**OPENAI_RESPONSE, "model": "some-unknown-model"}
    _openai_call(dvara.wrap(make_openai(json_handler(body))))
    t = _only_trace()
    assert t["model"] == "some-unknown-model"
    assert t["input_tokens"] == 12
    assert t["cost_usd"] is None


def test_missing_usage_does_not_crash() -> None:
    body = {k: v for k, v in OPENAI_RESPONSE.items() if k != "usage"}
    resp = _openai_call(dvara.wrap(make_openai(json_handler(body))))
    assert resp.choices[0].message.content == "Hello from OpenAI"
    t = _only_trace()
    assert t["input_tokens"] is None and t["output_tokens"] is None
    assert t["total_tokens"] is None and t["cost_usd"] is None
    assert t["status"] == "success"


# --- error paths ---------------------------------------------------------------------


def test_openai_api_error_is_reraised_and_traced() -> None:
    handler = json_handler({"error": {"message": "slow down", "type": "rate_limit"}}, 429)
    client = dvara.wrap(make_openai(handler))
    with pytest.raises(openai.RateLimitError) as excinfo:
        _openai_call(client)
    assert excinfo.value.status_code == 429

    t = _only_trace()
    assert t["status"] == "error"
    assert t["error_type"] == "RateLimitError"
    assert "slow down" in t["error_message"]
    assert t["model"] == "gpt-4o-mini"  # from the request
    assert t["input_tokens"] is None and t["cost_usd"] is None
    assert t["latency_ms"] >= 0


def test_anthropic_api_error_is_reraised_and_traced() -> None:
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    client = dvara.wrap(make_anthropic(json_handler(body, 400)))
    with pytest.raises(anthropic.BadRequestError):
        _anthropic_call(client)
    t = _only_trace()
    assert t["status"] == "error"
    assert t["error_type"] == "BadRequestError"
    assert t["provider"] == "anthropic"


def test_same_exception_object_is_reraised() -> None:
    client = make_openai()
    boom = RuntimeError("network down")

    def failing(*args: Any, **kwargs: Any) -> Any:
        raise boom

    client.chat.completions.create = failing  # type: ignore[method-assign]
    dvara.wrap(client)
    with pytest.raises(RuntimeError) as excinfo:
        _openai_call(client)
    assert excinfo.value is boom
    assert _only_trace()["error_type"] == "RuntimeError"


def test_storage_failure_still_returns_response(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken_insert(record: storage.TraceRecord) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(storage, "insert_trace", broken_insert)
    client = dvara.wrap(make_openai())
    with caplog.at_level(logging.WARNING, logger="dvara"):
        resp = _openai_call(client)
    assert resp.choices[0].message.content == "Hello from OpenAI"
    assert "failed to record trace" in caplog.text


def test_storage_failure_on_error_path_reraises_original(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(storage, "insert_trace", lambda record: 1 / 0)
    handler = json_handler({"error": {"message": "nope"}}, 500)
    client = dvara.wrap(make_openai(handler))
    with caplog.at_level(logging.WARNING, logger="dvara"):
        with pytest.raises(openai.InternalServerError):
            _openai_call(client)
    assert "failed to record trace" in caplog.text


# --- wrapping behavior ---------------------------------------------------------------


def test_stream_passes_through_untraced() -> None:
    client = make_openai()
    sentinel = object()
    client.chat.completions.create = lambda *a, **k: sentinel  # type: ignore[method-assign]
    dvara.wrap(client)
    assert _openai_call(client, stream=True) is sentinel
    assert storage.query_traces() == []


def test_double_wrap_records_once_with_latest_settings() -> None:
    client = make_openai()
    dvara.wrap(client, metadata={"v": 1})
    dvara.wrap(client, metadata={"v": 2})
    _openai_call(client)
    assert _only_trace()["metadata"] == {"v": 2}


def test_other_clients_are_not_affected() -> None:
    dvara.wrap(make_openai())
    _openai_call(make_openai())
    assert storage.query_traces() == []


@pytest.mark.parametrize(
    "client",
    [
        object(),
        "not a client",
        openai.AsyncOpenAI(api_key="test-key"),
        anthropic.AsyncAnthropic(api_key="test-key"),
    ],
)
def test_unsupported_clients_raise_type_error(client: object) -> None:
    with pytest.raises(TypeError):
        dvara.wrap(client)
