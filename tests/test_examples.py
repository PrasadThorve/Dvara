"""The quickstart example must run cleanly without API keys (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from dvara import storage

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"


def test_quickstart_without_keys(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    spec = importlib.util.spec_from_file_location("quickstart", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main() == 0
    out = capsys.readouterr().out
    assert "OpenAI: skipped" in out
    assert "Anthropic: skipped" in out
    assert "No API keys found" in out
    assert storage.count_traces() == 0
