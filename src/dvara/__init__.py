"""Dvara: lightweight tracing, cost tracking and a local dashboard for LLM calls."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from dvara.pricing import set_price
from dvara.storage import get_traces
from dvara.wrapper import wrap

try:
    __version__: str = version("dvara-ai")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0"

__all__ = ["wrap", "get_traces", "set_price"]
