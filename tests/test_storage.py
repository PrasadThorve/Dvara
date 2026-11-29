"""Tests for dvara.storage."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from dvara import storage
from dvara.storage import TraceRecord


def _record(**overrides: object) -> TraceRecord:
    fields: dict[str, object] = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "input_tokens": 100,
        "output_tokens": 50,
        "cost_usd": 0.000045,
        "latency_ms": 123.4,
    }
    fields.update(overrides)
    return TraceRecord(**fields)  # type: ignore[arg-type]


def test_default_db_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(storage.DB_PATH_ENV)
    assert storage.get_db_path() == Path.home() / ".dvara" / "traces.db"


def test_env_db_path(isolated_db: Path) -> None:
    assert storage.get_db_path() == isolated_db


def test_creates_parent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nested = tmp_path / "a" / "b" / "traces.db"
    monkeypatch.setenv(storage.DB_PATH_ENV, str(nested))
    storage.get_connection()
    assert nested.exists()


def test_wal_mode_enabled() -> None:
    conn = storage.get_connection()
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_connection_is_reused() -> None:
    assert storage.get_connection() is storage.get_connection()


def test_connection_reopens_when_path_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = storage.get_connection()
    monkeypatch.setenv(storage.DB_PATH_ENV, str(tmp_path / "other.db"))
    second = storage.get_connection()
    assert first is not second
    assert (tmp_path / "other.db").exists()


def test_schema_columns_match_spec() -> None:
    conn = storage.get_connection()
    cols = [row[1] for row in conn.execute("PRAGMA table_info(traces)")]
    assert cols == [
        "id", "timestamp", "provider", "model", "input_tokens", "output_tokens",
        "total_tokens", "cost_usd", "latency_ms", "status", "error_type",
        "error_message", "metadata", "prompt", "response", "fallback_used",
    ]
    assert conn.execute("PRAGMA user_version").fetchone()[0] == storage.SCHEMA_VERSION


def test_record_defaults() -> None:
    rec = _record()
    assert len(rec.id) == 32
    assert datetime.fromisoformat(rec.timestamp).utcoffset().total_seconds() == 0
    assert rec.total_tokens == 150
    assert rec.status == "success"
    assert rec.fallback_used == 0
    assert rec.prompt is None and rec.response is None


def test_insert_and_query_round_trip() -> None:
    rec = _record(metadata={"user": "u1", "feature": "chat"})
    storage.insert_trace(rec)
    [row] = storage.query_traces()
    assert row["id"] == rec.id
    assert row["model"] == "gpt-4o-mini"
    assert row["input_tokens"] == 100
    assert row["output_tokens"] == 50
    assert row["total_tokens"] == 150
    assert row["cost_usd"] == pytest.approx(0.000045)
    assert row["metadata"] == {"user": "u1", "feature": "chat"}
    assert row["fallback_used"] == 0
    assert row["prompt"] is None and row["response"] is None


def test_error_trace_with_nulls() -> None:
    storage.insert_trace(
        TraceRecord(
            provider="anthropic",
            model="claude-opus-5-5",
            status="error",
            error_type="RateLimitError",
            error_message="slow down",
            latency_ms=12.0,
        )
    )
    [row] = storage.query_traces()
    assert row["status"] == "error"
    assert row["error_type"] == "RateLimitError"
    assert row["input_tokens"] is None
    assert row["total_tokens"] is None
    assert row["cost_usd"] is None
    assert row["metadata"] is None


def test_non_json_metadata_is_stringified() -> None:
    when = datetime(2026, 1, 2, 3, 4, 5)
    storage.insert_trace(_record(metadata={"when": when, "path": Path("/x")}))
    [row] = storage.query_traces()
    assert row["metadata"] == {"when": str(when), "path": "/x"}


def test_newest_first_and_limit() -> None:
    for i in range(5):
        storage.insert_trace(_record(timestamp=f"2026-01-0{i + 1}T00:00:00+00:00"))
    rows = storage.query_traces(limit=3)
    assert [r["timestamp"][:10] for r in rows] == ["2026-01-05", "2026-01-04", "2026-01-03"]


def test_filters() -> None:
    storage.insert_trace(_record(model="gpt-4o"))
    storage.insert_trace(_record(model="gpt-4o-mini"))
    storage.insert_trace(_record(model="gpt-4o-mini", status="error"))
    assert len(storage.query_traces(model="gpt-4o-mini")) == 2
    assert len(storage.query_traces(status="error")) == 1
    assert len(storage.query_traces(model="gpt-4o-mini", status="success")) == 1
    assert storage.query_traces(model="nope") == []


def test_clear_traces() -> None:
    for _ in range(3):
        storage.insert_trace(_record())
    assert storage.clear_traces() == 3
    assert storage.query_traces() == []
    assert storage.clear_traces() == 0
