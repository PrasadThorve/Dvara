"""Tests for the dvara CLI (logs, stats, clear)."""

from __future__ import annotations

import socket
import sys
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from dvara import storage
from dvara.cli import app, fmt_cost, fmt_latency
from dvara.storage import TraceRecord

runner = CliRunner()


@pytest.fixture(autouse=True)
def plain_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("NO_COLOR", "1")


def run(*args: str, input: str | None = None) -> Result:
    return runner.invoke(app, list(args), input=input)


def _seed() -> None:
    storage.insert_trace(
        TraceRecord(provider="openai", model="gpt-4o-mini", input_tokens=1200, output_tokens=300,
                    cost_usd=0.00036, latency_ms=845)
    )
    storage.insert_trace(
        TraceRecord(provider="anthropic", model="claude-opus-5-5", status="error",
                    error_type="RateLimitError", latency_ms=2300)
    )
    storage.insert_trace(
        TraceRecord(provider="openai", model="mystery", input_tokens=10, output_tokens=10, latency_ms=50)
    )


def test_formatters() -> None:
    assert fmt_cost(None) == "—"
    assert fmt_cost(0.00036) == "$0.000360"
    assert fmt_cost(0.011272) == "$0.0113"
    assert fmt_cost(12.345) == "$12.35"
    assert fmt_latency(845.2) == "845 ms"
    assert fmt_latency(2300) == "2.3 s"


# --- logs ----------------------------------------------------------------------------


def test_logs_empty() -> None:
    result = run("logs")
    assert result.exit_code == 0
    assert "No traces yet" in result.output


def test_logs_shows_rows() -> None:
    _seed()
    result = run("logs")
    assert result.exit_code == 0
    for text in ("gpt-4o-mini", "claude-opus-5-5", "1,200", "$0.000360", "845 ms", "2.3 s",
                 "success", "error", "RateLimitError"):
        assert text in result.output


def test_logs_filters_and_limit() -> None:
    _seed()
    out = run("logs", "--status", "error").output
    assert "claude-opus-5-5" in out and "gpt-4o-mini" not in out
    out = run("logs", "--model", "gpt-4o-mini").output
    assert "gpt-4o-mini" in out and "claude-opus-5-5" not in out
    assert "Last 1 traces" in run("logs", "-n", "1").output
    assert "No traces match" in run("logs", "--model", "nope").output


def test_logs_invalid_status() -> None:
    assert run("logs", "--status", "failed").exit_code == 2


# --- stats ---------------------------------------------------------------------------


def test_stats_empty() -> None:
    result = run("stats")
    assert result.exit_code == 0
    assert "No traces yet" in result.output


def test_stats_output() -> None:
    _seed()
    result = run("stats")
    assert result.exit_code == 0
    out = result.output
    assert "Calls" in out and "3" in out
    assert "1 errors, 33.3%" in out
    assert "$0.000360" in out
    assert "By model" in out and "claude-opus-5-5" in out
    assert "no known price" in out  # "mystery" has an unknown cost
    mystery_row = next(line for line in out.splitlines() if "mystery" in line)
    assert "—*" in mystery_row and "$0.000000" not in mystery_row


def test_stats_model_filter() -> None:
    _seed()
    out = run("stats", "--model", "gpt-4o-mini").output
    assert "gpt-4o-mini" in out and "claude-opus-5-5" not in out
    assert "No traces match" in run("stats", "--model", "nope").output


# --- clear ---------------------------------------------------------------------------


def test_clear_empty() -> None:
    result = run("clear")
    assert result.exit_code == 0
    assert "No traces to delete" in result.output


def test_clear_aborted_keeps_data() -> None:
    _seed()
    result = run("clear", input="n\n")
    assert result.exit_code == 1
    assert "Delete all 3 traces" in result.output
    assert storage.count_traces() == 3


def test_clear_confirmed() -> None:
    _seed()
    result = run("clear", input="y\n")
    assert result.exit_code == 0
    assert "Deleted 3 traces" in result.output
    assert storage.count_traces() == 0


# --- ui ------------------------------------------------------------------------------


@pytest.fixture
def fake_uvicorn(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace uvicorn.run and the browser opener so `dvara ui` returns immediately."""
    import uvicorn

    from dvara import cli

    calls: dict[str, Any] = {"opened": []}

    def fake_run(app: Any, **kwargs: Any) -> None:
        calls["app"], calls["run"] = app, kwargs

    class ImmediateTimer:
        def __init__(self, interval: float, fn: Any, args: tuple[Any, ...] = ()) -> None:
            self.fn, self.args, self.daemon = fn, args, False

        def start(self) -> None:
            self.fn(*self.args)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(cli.threading, "Timer", ImmediateTimer)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: calls["opened"].append(url))
    return calls


def test_ui_runs_on_localhost_without_browser(fake_uvicorn: dict[str, Any]) -> None:
    result = run("ui", "--no-browser", "--port", "4321")
    assert result.exit_code == 0, result.output
    assert fake_uvicorn["run"]["host"] == "127.0.0.1"
    assert fake_uvicorn["run"]["port"] == 4321
    assert fake_uvicorn["opened"] == []
    assert "http://127.0.0.1:4321" in result.output


def test_ui_opens_browser_by_default(fake_uvicorn: dict[str, Any]) -> None:
    result = run("ui", "--port", "4322")
    assert result.exit_code == 0, result.output
    assert fake_uvicorn["opened"] == ["http://127.0.0.1:4322"]


def test_ui_without_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    result = run("ui")
    assert result.exit_code == 1
    assert 'pip install "dvara-ai[ui]"' in result.output


def test_ui_port_in_use(fake_uvicorn: dict[str, Any]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        busy_port = sock.getsockname()[1]
        result = run("ui", "--no-browser", "--port", str(busy_port))
    assert result.exit_code == 1
    assert "already in use" in result.output
    assert "run" not in fake_uvicorn


def test_clear_yes_skips_prompt() -> None:
    _seed()
    result = run("clear", "--yes")
    assert result.exit_code == 0
    assert "Delete all" not in result.output
    assert storage.count_traces() == 0
