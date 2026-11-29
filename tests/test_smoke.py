"""Smoke tests for the package skeleton."""

from __future__ import annotations

from typer.testing import CliRunner

import dvara
from dvara.cli import app

runner = CliRunner()


def test_public_api() -> None:
    assert dvara.__all__ == ["wrap", "get_traces", "set_price"]
    for name in dvara.__all__:
        assert callable(getattr(dvara, name))


def test_version() -> None:
    assert dvara.__version__ == "0.1.0"


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("logs", "stats", "clear", "ui"):
        assert command in result.output


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output
