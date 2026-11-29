"""Tests for storage.get_timeseries."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from dvara import storage
from dvara.storage import TraceRecord

NOW = datetime(2026, 11, 29, 18, 30, tzinfo=timezone.utc)


def _add(ts: str, **kw: object) -> None:
    storage.insert_trace(TraceRecord(timestamp=ts, **kw))  # type: ignore[arg-type]


def test_invalid_bucket() -> None:
    with pytest.raises(ValueError, match="bucket"):
        storage.get_timeseries("week")


def test_hour_buckets_aggregate_and_fill_gaps() -> None:
    _add("2026-11-29T18:05:00+00:00", cost_usd=0.10, latency_ms=100)
    _add("2026-11-29T18:59:59+00:00", cost_usd=0.20, latency_ms=300, status="error")
    _add("2026-11-29T15:10:00+00:00", cost_usd=0.05, latency_ms=50)
    _add("2026-11-27T10:00:00+00:00", cost_usd=9.99)  # older than 48h → excluded

    series = storage.get_timeseries("hour", now=NOW)
    assert len(series) == 48
    assert series[0]["bucket"] == "2026-11-27T19:00:00+00:00"
    assert series[-1]["bucket"] == "2026-11-29T18:00:00+00:00"

    last = series[-1]
    assert (last["calls"], last["errors"]) == (2, 1)
    assert last["cost_usd"] == pytest.approx(0.30)
    assert last["avg_latency_ms"] == pytest.approx(200)

    by_bucket = {s["bucket"]: s for s in series}
    assert by_bucket["2026-11-29T15:00:00+00:00"]["calls"] == 1
    empty = by_bucket["2026-11-29T16:00:00+00:00"]
    assert (empty["calls"], empty["cost_usd"], empty["avg_latency_ms"]) == (0, 0.0, None)
    assert sum(s["calls"] for s in series) == 3


def test_day_buckets() -> None:
    _add("2026-11-29T01:00:00+00:00", cost_usd=1.0)
    _add("2026-11-29T23:00:00+00:00", cost_usd=2.0)
    _add("2026-11-20T12:00:00+00:00", cost_usd=0.5)
    _add("2026-10-01T12:00:00+00:00", cost_usd=100.0)  # older than 30 days → excluded

    series = storage.get_timeseries("day", now=NOW)
    assert len(series) == 30
    assert series[0]["bucket"] == "2026-10-31T00:00:00+00:00"
    assert series[-1]["bucket"] == "2026-11-29T00:00:00+00:00"
    assert series[-1]["calls"] == 2
    assert series[-1]["cost_usd"] == pytest.approx(3.0)
    assert sum(s["cost_usd"] for s in series) == pytest.approx(3.5)


def test_empty_db() -> None:
    series = storage.get_timeseries("hour", now=NOW)
    assert len(series) == 48
    assert all(s["calls"] == 0 for s in series)
