"""Model price table and cost calculation.

Prices are USD per 1M tokens (standard tier, global routing) from the official pages:

- OpenAI:    https://developers.openai.com/api/docs/pricing
- Anthropic: https://platform.claude.com/docs/en/about-claude/pricing

Not modelled (v0.1): prompt-cache read/write rates, batch discounts, fast mode,
data-residency uplifts. Models missing from the table get ``cost_usd = None``;
add them with :func:`set_price`.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

logger = logging.getLogger(__name__)

PRICES_UPDATED = "2026-11-29"


class ModelPrice(NamedTuple):
    """USD price per 1M tokens, with an optional higher tier for long prompts."""

    input_per_1m: float
    output_per_1m: float
    long_context_threshold: int | None = None
    """Prompts with more input tokens than this use the ``long_*`` prices."""
    long_input_per_1m: float | None = None
    long_output_per_1m: float | None = None


def _openai_long(input_: float, output: float, long_in: float, long_out: float) -> ModelPrice:
    # OpenAI charges higher rates above 272K input tokens on its newer models.
    return ModelPrice(input_, output, 272_000, long_in, long_out)


PRICES: dict[str, ModelPrice] = {
    # --- OpenAI ---------------------------------------------------------------
    "gpt-6.2-astra": _openai_long(8.00, 40.00, 16.00, 60.00),
    "gpt-6.2-sol": _openai_long(2.00, 10.00, 4.00, 15.00),
    "gpt-6.1-sol": _openai_long(2.00, 10.00, 4.00, 15.00),
    "gpt-6.1-terra": _openai_long(1.00, 5.00, 2.00, 7.50),
    "gpt-6-astra": _openai_long(10.00, 50.00, 20.00, 75.00),
    "gpt-6-sol": _openai_long(2.00, 10.00, 4.00, 15.00),
    "gpt-6-luna": _openai_long(0.10, 0.50, 0.20, 0.75),
    # gpt-5.6-sol is on promotional pricing until 2026-11-30; re-check after.
    "gpt-5.6-sol": _openai_long(4.00, 20.00, 8.00, 30.00),
    "gpt-5.6-terra": _openai_long(2.00, 12.00, 4.00, 18.00),
    "gpt-5.6-luna": _openai_long(0.20, 1.20, 0.40, 1.80),
    "gpt-5.5": _openai_long(5.00, 30.00, 10.00, 45.00),
    "gpt-5.5-pro": _openai_long(30.00, 180.00, 60.00, 270.00),
    "gpt-5.4": _openai_long(2.50, 15.00, 5.00, 22.50),
    "gpt-5.4-pro": _openai_long(30.00, 180.00, 60.00, 270.00),
    "gpt-5.4-mini": ModelPrice(0.75, 4.50),
    "gpt-5.4-nano": ModelPrice(0.20, 1.25),
    "gpt-5.3-codex": ModelPrice(1.75, 14.00),
    "gpt-5.2": ModelPrice(1.75, 14.00),
    "gpt-5.2-pro": ModelPrice(21.00, 168.00),
    "gpt-5.1": ModelPrice(1.25, 10.00),
    "gpt-5": ModelPrice(1.25, 10.00),
    "gpt-5-mini": ModelPrice(0.25, 2.00),
    "gpt-5-nano": ModelPrice(0.05, 0.40),
    "gpt-5-pro": ModelPrice(15.00, 120.00),
    "gpt-5-search-api": ModelPrice(1.25, 10.00),
    "chat-latest": ModelPrice(5.00, 30.00),
    "gpt-4.1": ModelPrice(2.00, 8.00),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "o3": ModelPrice(2.00, 8.00),
    "o3-pro": ModelPrice(20.00, 80.00),
    # --- Anthropic ------------------------------------------------------------
    "claude-fable-5-2": ModelPrice(8.00, 40.00),
    "claude-mythos-5-2": ModelPrice(8.00, 40.00),
    "claude-fable-5-1": ModelPrice(10.00, 50.00),
    "claude-mythos-5-1": ModelPrice(10.00, 50.00),
    "claude-fable-5": ModelPrice(10.00, 50.00),
    "claude-mythos-5": ModelPrice(10.00, 50.00),
    "claude-opus-5-5": ModelPrice(4.00, 20.00),
    "claude-opus-5": ModelPrice(5.00, 25.00),
    "claude-opus-4-8": ModelPrice(5.00, 25.00),
    "claude-opus-4-7": ModelPrice(5.00, 25.00),
    "claude-opus-4-6": ModelPrice(5.00, 25.00),
    "claude-opus-4-5": ModelPrice(5.00, 25.00),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00),
    "claude-sonnet-5": ModelPrice(2.00, 10.00),
    "claude-sonnet-4-6": ModelPrice(3.00, 15.00),
    "claude-sonnet-4-5": ModelPrice(3.00, 15.00),
    # Haiku 5.5 is priced by prompt length: higher rates above 100K input tokens.
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00),
}

_custom_prices: dict[str, ModelPrice] = {}

# A key matches a model name if the name equals the key or continues with one of
# these characters, so dated names (gpt-4o-mini-2024-07-18, claude-x@20250101)
# match while unrelated versions (gpt-5 vs gpt-5.7-foo) don't.
_BOUNDARY_CHARS = ("-", "@")


def set_price(model: str, input_per_1m: float, output_per_1m: float) -> None:
    """Add or override the USD price per 1M input / output tokens for ``model``.

    The name is matched the same way as built-in entries: exact name, or as a
    prefix of a dated/suffixed model name (longest match wins). Custom prices
    take precedence over built-in ones with the same name.

    Args:
        model: Model name or prefix (e.g. ``"gpt-4o-mini"``).
        input_per_1m: USD per 1M input tokens.
        output_per_1m: USD per 1M output tokens.

    Raises:
        ValueError: If ``model`` is empty or a price is negative or not a finite number.
    """
    key = model.strip().lower() if isinstance(model, str) else ""
    if not key:
        raise ValueError("model must be a non-empty string")
    for name, value in (("input_per_1m", input_per_1m), ("output_per_1m", output_per_1m)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    _custom_prices[key] = ModelPrice(float(input_per_1m), float(output_per_1m))


def get_price(model: str | None) -> ModelPrice | None:
    """Return the price entry for ``model`` by longest-prefix match, or None if unknown."""
    if not model:
        return None
    name = model.strip().lower()
    table = {**PRICES, **_custom_prices}
    if name in table:
        return table[name]
    best: str | None = None
    for key in table:
        if (
            name.startswith(key)
            and name[len(key)] in _BOUNDARY_CHARS
            and (best is None or len(key) > len(best))
        ):
            best = key
    return table[best] if best is not None else None


def calculate_cost(
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    """Return the USD cost of a call, or None if the model or token counts are unknown.

    Never raises: any unexpected error is logged and treated as an unknown cost.
    """
    try:
        if input_tokens is None or output_tokens is None:
            return None
        price = get_price(model)
        if price is None:
            return None
        input_rate, output_rate = price.input_per_1m, price.output_per_1m
        if (
            price.long_context_threshold is not None
            and input_tokens > price.long_context_threshold
            and price.long_input_per_1m is not None
            and price.long_output_per_1m is not None
        ):
            input_rate, output_rate = price.long_input_per_1m, price.long_output_per_1m
        return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    except Exception:  # noqa: BLE001 - cost must never break tracing
        logger.warning("dvara: could not calculate cost for model %r", model, exc_info=True)
        return None


def _reset_custom_prices() -> None:
    """Remove all prices added with :func:`set_price` (used by tests)."""
    _custom_prices.clear()
