"""Tests for scripts/seed_demo_data.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from dvara import storage

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "seed_demo_data.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_demo_data", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_inserts_realistic_traces(capsys: pytest.CaptureFixture[str]) -> None:
    seed = _load_script()
    assert seed.main(["--count", "200", "--seed", "1"]) == 0
    assert "Inserted 200 demo traces" in capsys.readouterr().out

    traces = storage.get_traces(limit=1000)
    assert len(traces) == 200
    assert {t["provider"] for t in traces} == {"openai", "anthropic"}
    assert any(t["status"] == "error" for t in traces)
    assert any(t["prompt"] is not None for t in traces)

    success = [t for t in traces if t["status"] == "success"]
    priced = [t for t in success if t["model"] != "my-finetuned-model"]
    assert priced and all(t["cost_usd"] is not None for t in priced)
    assert all(t["cost_usd"] is None for t in success if t["model"] == "my-finetuned-model")


def test_seed_clear_replaces_existing() -> None:
    seed = _load_script()
    seed.main(["--count", "10"])
    seed.main(["--count", "5", "--clear"])
    assert storage.count_traces() == 5
