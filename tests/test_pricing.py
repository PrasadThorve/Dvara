"""Tests for dvara.pricing."""

from __future__ import annotations

from datetime import date

import pytest

import dvara
from dvara import pricing
from dvara.pricing import ModelPrice, calculate_cost, get_price


def test_prices_updated_is_a_date() -> None:
    date.fromisoformat(pricing.PRICES_UPDATED)


def test_all_prices_non_negative() -> None:
    for key, price in pricing.PRICES.items():
        assert key == key.lower()
        assert price.input_per_1m >= 0 and price.output_per_1m >= 0


def test_exact_match() -> None:
    assert get_price("gpt-4o-mini") == ModelPrice(0.15, 0.60)
    assert get_price("claude-opus-5-5") == ModelPrice(4.00, 20.00)


def test_dated_name_uses_longest_prefix() -> None:
    assert get_price("gpt-4o-mini-2024-07-18") == pricing.PRICES["gpt-4o-mini"]
    assert get_price("gpt-4o-2024-08-06") == pricing.PRICES["gpt-4o"]
    assert get_price("claude-sonnet-4-5-20250929") == pricing.PRICES["claude-sonnet-4-5"]
    assert get_price("claude-opus-4-5@20251101") == pricing.PRICES["claude-opus-4-5"]


def test_prefix_requires_boundary() -> None:
    # "gpt-5" must not price an unknown "gpt-5.7-*" model.
    assert get_price("gpt-5.7-foo") is None
    assert get_price("o3x") is None


def test_case_insensitive() -> None:
    assert get_price("GPT-4o-Mini") == pricing.PRICES["gpt-4o-mini"]


@pytest.mark.parametrize("model", ["totally-unknown", "", None])
def test_unknown_model(model: str | None) -> None:
    assert get_price(model) is None
    assert calculate_cost(model, 10, 10) is None


def test_cost_math() -> None:
    # gpt-4o-mini: $0.15 in / $0.60 out per 1M
    assert calculate_cost("gpt-4o-mini", 1_000, 500) == pytest.approx(0.00045)


def test_long_context_tier() -> None:
    # claude-haiku-5-5: $0.10/$0.50 up to 100K input tokens, $0.50/$2.50 above.
    assert calculate_cost("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert calculate_cost("claude-haiku-5-5", 100_001, 1_000_000) == pytest.approx(
        100_001 * 0.50 / 1e6 + 2.50
    )


def test_missing_tokens() -> None:
    assert calculate_cost("gpt-4o", None, 10) is None
    assert calculate_cost("gpt-4o", 10, None) is None


def test_calculate_cost_never_raises() -> None:
    assert calculate_cost("gpt-4o", "lots", 1) is None  # type: ignore[arg-type]


def test_set_price_new_model() -> None:
    dvara.set_price("my-local-model", 1.0, 2.0)
    assert get_price("my-local-model-v2") == ModelPrice(1.0, 2.0)
    assert calculate_cost("my-local-model", 1_000_000, 1_000_000) == pytest.approx(3.0)


def test_set_price_overrides_builtin() -> None:
    dvara.set_price("GPT-4o", 9.0, 9.0)
    assert get_price("gpt-4o") == ModelPrice(9.0, 9.0)
    # Longer built-in prefix still wins for a more specific model.
    assert get_price("gpt-4o-mini") == pricing.PRICES["gpt-4o-mini"]


@pytest.mark.parametrize(
    ("model", "inp", "out"),
    [("m", -1, 1), ("m", 1, -0.5), ("m", float("nan"), 1), ("m", "1", 1), ("", 1, 1)],
)
def test_set_price_rejects_bad_input(model: str, inp: object, out: object) -> None:
    with pytest.raises(ValueError):
        dvara.set_price(model, inp, out)  # type: ignore[arg-type]
