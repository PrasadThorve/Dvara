"""Shared fixtures: every test gets its own temporary trace DB and clean price overrides."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import openai
import pytest

from dvara import pricing, storage


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point DVARA_DB_PATH at a temp file and reset module state afterwards."""
    db_path = tmp_path / "traces.db"
    monkeypatch.setenv(storage.DB_PATH_ENV, str(db_path))
    storage.close_connection()
    pricing._reset_custom_prices()
    yield db_path
    storage.close_connection()
    pricing._reset_custom_prices()


# --- mocked SDK clients (real SDK objects, fake HTTP transport) ---------------------

Handler = Callable[[httpx2.Request], httpx2.Response]

OPENAI_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1_700_000_000,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from OpenAI"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
}

ANTHROPIC_RESPONSE: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": "Hello from Claude"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 20, "output_tokens": 8},
}


def json_handler(body: dict[str, Any], status: int = 200) -> Handler:
    """Return a transport handler that always answers with ``body``."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=body)

    return handler


def make_openai(handler: Handler | None = None) -> openai.OpenAI:
    """A real OpenAI client whose HTTP calls go to ``handler`` (no network)."""
    transport = httpx2.MockTransport(handler or json_handler(OPENAI_RESPONSE))
    return openai.OpenAI(
        api_key="test-key",
        http_client=openai.DefaultHttpxClient(transport=transport),
        max_retries=0,
    )


def make_anthropic(handler: Handler | None = None) -> anthropic.Anthropic:
    """A real Anthropic client whose HTTP calls go to ``handler`` (no network)."""
    transport = httpx2.MockTransport(handler or json_handler(ANTHROPIC_RESPONSE))
    return anthropic.Anthropic(
        api_key="test-key",
        http_client=anthropic.DefaultHttpxClient(transport=transport),
        max_retries=0,
    )
