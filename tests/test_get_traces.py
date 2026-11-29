"""Tests for dvara.get_traces."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

import dvara
from dvara import storage
from dvara.storage import TraceRecord


def _seed() -> None:
    storage.insert_trace(TraceRecord(model="gpt-4o", timestamp="2026-01-01T00:00:00+00:00", metadata={"a": 1}))
    storage.insert_trace(TraceRecord(model="gpt-4o-mini", timestamp="2026-01-02T00:00:00+00:00"))
    storage.insert_trace(
        TraceRecord(model="gpt-4o-mini", status="error", timestamp="2026-01-03T00:00:00+00:00")
    )


def test_returns_dicts_newest_first() -> None:
    _seed()
    traces = dvara.get_traces()
    assert [t["timestamp"][:10] for t in traces] == ["2026-01-03", "2026-01-02", "2026-01-01"]
    assert traces[-1]["metadata"] == {"a": 1}
    assert set(traces[0]) == set(storage.COLUMNS)


def test_filters_and_limit() -> None:
    _seed()
    assert len(dvara.get_traces(limit=2)) == 2
    assert len(dvara.get_traces(model="gpt-4o-mini")) == 2
    assert [t["status"] for t in dvara.get_traces(status="error")] == ["error"]
    assert dvara.get_traces(model="gpt-4o-mini", status="success")[0]["model"] == "gpt-4o-mini"


def test_empty_db() -> None:
    assert dvara.get_traces() == []


def test_invalid_status() -> None:
    with pytest.raises(ValueError, match="status"):
        dvara.get_traces(status="failed")


def test_dataframe_without_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pandas", None)  # makes `import pandas` fail
    with pytest.raises(ImportError, match="pip install pandas"):
        dvara.get_traces(as_dataframe=True)


def test_dataframe_with_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class FakeDataFrame:
        def __init__(self, data: list[dict[str, Any]], columns: list[str]) -> None:
            calls["data"], calls["columns"] = data, columns

    fake_pandas = types.ModuleType("pandas")
    fake_pandas.DataFrame = FakeDataFrame  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)

    _seed()
    df = dvara.get_traces(limit=2, as_dataframe=True)
    assert isinstance(df, FakeDataFrame)
    assert calls["columns"] == list(storage.COLUMNS)
    assert len(calls["data"]) == 2
