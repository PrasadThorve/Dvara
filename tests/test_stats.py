"""Tests for storage.get_stats."""

from __future__ import annotations

import pytest

from dvara import storage
from dvara.storage import TraceRecord


def _seed() -> None:
    rows = [
        TraceRecord(model="gpt-4o", input_tokens=100, output_tokens=50, cost_usd=0.01, latency_ms=100),
        TraceRecord(model="gpt-4o", input_tokens=200, output_tokens=100, cost_usd=0.02, latency_ms=300),
        TraceRecord(model="gpt-4o", status="error", error_type="RateLimitError", latency_ms=20),
        TraceRecord(model="claude-opus-5-5", input_tokens=10, output_tokens=10, cost_usd=0.5, latency_ms=1000),
        TraceRecord(model="mystery", input_tokens=5, output_tokens=5, latency_ms=80),
    ]
    for r in rows:
        storage.insert_trace(r)


def test_empty_db() -> None:
    stats = storage.get_stats()
    t = stats["totals"]
    assert (t["calls"], t["errors"], t["total_tokens"], t["cost_usd"]) == (0, 0, 0, 0.0)
    assert t["error_rate"] == 0.0
    assert t["avg_latency_ms"] is None
    assert stats["by_model"] == []


def test_totals() -> None:
    _seed()
    t = storage.get_stats()["totals"]
    assert t["calls"] == 5
    assert t["errors"] == 1
    assert t["error_rate"] == pytest.approx(0.2)
    assert (t["input_tokens"], t["output_tokens"], t["total_tokens"]) == (315, 165, 480)
    assert t["cost_usd"] == pytest.approx(0.53)
    assert t["avg_latency_ms"] == pytest.approx((100 + 300 + 20 + 1000 + 80) / 5)
    assert t["unknown_cost_calls"] == 1  # "mystery"; the error trace doesn't count


def test_by_model_breakdown_and_order() -> None:
    _seed()
    by_model = storage.get_stats()["by_model"]
    assert [m["model"] for m in by_model] == ["claude-opus-5-5", "gpt-4o", "mystery"]
    gpt = by_model[1]
    assert (gpt["calls"], gpt["errors"], gpt["total_tokens"]) == (3, 1, 450)
    assert gpt["cost_usd"] == pytest.approx(0.03)
    assert gpt["error_rate"] == pytest.approx(1 / 3)
    assert gpt["avg_latency_ms"] == pytest.approx(140)
    assert by_model[2]["unknown_cost_calls"] == 1


def test_model_filter() -> None:
    _seed()
    stats = storage.get_stats(model="gpt-4o")
    assert stats["totals"]["calls"] == 3
    assert [m["model"] for m in stats["by_model"]] == ["gpt-4o"]
