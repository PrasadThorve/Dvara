"""Overhead benchmark: wrapped vs unwrapped calls on a mocked client.

The mocked ``create`` returns a prebuilt response instantly, so the difference is
dvara's own cost per call (usage extraction, cost lookup, SQLite write).
Run with ``uv run pytest tests/test_overhead.py -s`` to see the numbers.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import openai

import dvara
from dvara import storage

from .conftest import OPENAI_RESPONSE

N_CALLS = 2000
ROUNDS = 3
MAX_OVERHEAD_MS = 5.0  # generous bound so CI noise can't make this flaky


def _fast_client() -> openai.OpenAI:
    client = openai.OpenAI(api_key="test-key")
    response = openai.types.chat.ChatCompletion.model_validate(OPENAI_RESPONSE)
    client.chat.completions.create = lambda *a, **k: response  # type: ignore[method-assign]
    return client


def _per_call_ms(call: Callable[[], Any]) -> float:
    for _ in range(50):  # warm-up (also opens the DB connection)
        call()
    best = float("inf")
    for _ in range(ROUNDS):
        start = time.perf_counter()
        for _ in range(N_CALLS):
            call()
        best = min(best, (time.perf_counter() - start) * 1000 / N_CALLS)
    return best


def test_wrap_overhead() -> None:
    messages = [{"role": "user", "content": "hi"}]
    plain = _fast_client()
    wrapped = dvara.wrap(_fast_client())

    base_ms = _per_call_ms(lambda: plain.chat.completions.create(model="gpt-4o-mini", messages=messages))
    wrapped_ms = _per_call_ms(
        lambda: wrapped.chat.completions.create(model="gpt-4o-mini", messages=messages)
    )
    overhead_ms = wrapped_ms - base_ms

    print(
        f"\ndvara overhead: {overhead_ms * 1000:.1f} µs/call "
        f"(unwrapped {base_ms * 1000:.2f} µs, wrapped {wrapped_ms * 1000:.1f} µs, "
        f"best of {ROUNDS}×{N_CALLS} calls)"
    )
    assert len(storage.query_traces(limit=1)) == 1
    assert overhead_ms < MAX_OVERHEAD_MS
