"""Tests for the dashboard server endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from dvara import storage
from dvara.storage import TraceRecord
from dvara.ui.server import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), base_url="http://127.0.0.1:4000")


def _seed() -> None:
    now = datetime.now(timezone.utc).isoformat()
    storage.insert_trace(TraceRecord(timestamp=now, provider="openai", model="gpt-4o-mini",
                                     input_tokens=100, output_tokens=50, cost_usd=0.01, latency_ms=100,
                                     metadata={"feature": "chat"}))
    storage.insert_trace(TraceRecord(timestamp=now, provider="anthropic", model="claude-opus-5-5",
                                     input_tokens=10, output_tokens=10, cost_usd=0.5, latency_ms=300))
    storage.insert_trace(TraceRecord(timestamp=now, provider="openai", model="gpt-4o-mini",
                                     status="error", error_type="RateLimitError", latency_ms=20))


def test_index_page(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "<title>Dvara</title>" in res.text
    assert '/static/chart.umd.min.js' in res.text
    assert "cdn" not in res.text.lower()  # works offline: nothing loaded from a CDN


def test_chart_js_is_served(client: TestClient) -> None:
    res = client.get("/static/chart.umd.min.js")
    assert res.status_code == 200
    assert "Chart.js" in res.text[:300]


def test_traces_endpoint(client: TestClient) -> None:
    _seed()
    res = client.get("/api/traces")
    assert res.status_code == 200
    traces = res.json()
    assert len(traces) == 3
    assert set(traces[0]) == set(storage.COLUMNS)
    assert any(t["metadata"] == {"feature": "chat"} for t in traces)

    assert len(client.get("/api/traces", params={"limit": 2}).json()) == 2
    assert len(client.get("/api/traces", params={"model": "gpt-4o-mini"}).json()) == 2
    errors = client.get("/api/traces", params={"status": "error"}).json()
    assert [t["error_type"] for t in errors] == ["RateLimitError"]
    assert len(client.get("/api/traces", params={"model": ""}).json()) == 3  # empty = all


@pytest.mark.parametrize(
    "params", [{"status": "failed"}, {"limit": 0}, {"limit": 1001}, {"limit": "abc"}]
)
def test_traces_bad_params(client: TestClient, params: dict[str, object]) -> None:
    assert client.get("/api/traces", params=params).status_code == 422


def test_stats_endpoint(client: TestClient) -> None:
    _seed()
    data = client.get("/api/stats").json()
    t = data["totals"]
    assert (t["calls"], t["errors"]) == (3, 1)
    assert t["cost_usd"] == pytest.approx(0.51)
    assert t["error_rate"] == pytest.approx(1 / 3)
    assert [m["model"] for m in data["by_model"]] == ["claude-opus-5-5", "gpt-4o-mini"]


def test_stats_empty(client: TestClient) -> None:
    data = client.get("/api/stats").json()
    assert data["totals"]["calls"] == 0
    assert data["by_model"] == []


@pytest.mark.parametrize(("bucket", "length"), [("hour", 48), ("day", 30)])
def test_timeseries_endpoint(client: TestClient, bucket: str, length: int) -> None:
    _seed()
    series = client.get("/api/timeseries", params={"bucket": bucket}).json()
    assert len(series) == length
    assert series[-1]["calls"] == 3
    assert series[-1]["cost_usd"] == pytest.approx(0.51)


def test_timeseries_default_and_bad_bucket(client: TestClient) -> None:
    assert len(client.get("/api/timeseries").json()) == 48
    assert client.get("/api/timeseries", params={"bucket": "week"}).status_code == 422


def test_foreign_host_rejected() -> None:
    evil = TestClient(create_app(), base_url="http://evil.example.com")
    assert evil.get("/api/stats").status_code == 400


def test_localhost_name_allowed() -> None:
    local = TestClient(create_app(), base_url="http://localhost:4000")
    assert local.get("/api/stats").status_code == 200


def test_read_only(client: TestClient) -> None:
    assert client.post("/api/traces").status_code == 405
    assert client.delete("/api/traces").status_code == 405


def test_no_api_docs_exposed(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
