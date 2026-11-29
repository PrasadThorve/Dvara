"""Wraps OpenAI / Anthropic clients so every call is traced.

Tracing never changes what the caller sees: the original response object is
returned, and API exceptions are re-raised unchanged. If recording a trace fails,
a warning is logged and the call carries on.

Known limits (v0.1): streaming calls (``stream=True``) pass through untraced, and
clients derived with ``client.with_options(...)`` or ``.with_raw_response`` are not
traced, since the SDKs build fresh resource objects for them. Async clients are not
supported.
"""

from __future__ import annotations

import functools
import json
import logging
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, TypeVar

from dvara import storage
from dvara.pricing import calculate_cost

logger = logging.getLogger("dvara")

ClientT = TypeVar("ClientT")

_MAX_ERROR_MESSAGE = 2000
_WRAPPED_MARKER = "_dvara_wrapped"


# --- provider adapters ------------------------------------------------------------


class _Provider:
    """How to read tokens, model and content from one provider's request/response."""

    name: str
    input_attr: str
    output_attr: str

    def prompt(self, kwargs: Mapping[str, Any]) -> str | None:
        raise NotImplementedError

    def response_text(self, response: Any) -> str | None:
        raise NotImplementedError

    def tokens(self, response: Any) -> tuple[int | None, int | None]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None, None
        return _as_int(getattr(usage, self.input_attr, None)), _as_int(
            getattr(usage, self.output_attr, None)
        )


class _OpenAIProvider(_Provider):
    name = "openai"
    input_attr = "prompt_tokens"
    output_attr = "completion_tokens"

    def prompt(self, kwargs: Mapping[str, Any]) -> str | None:
        return _to_json(kwargs.get("messages"))

    def response_text(self, response: Any) -> str | None:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return None
        return getattr(getattr(choices[0], "message", None), "content", None)


class _AnthropicProvider(_Provider):
    name = "anthropic"
    input_attr = "input_tokens"
    output_attr = "output_tokens"

    def prompt(self, kwargs: Mapping[str, Any]) -> str | None:
        payload: dict[str, Any] = {}
        if kwargs.get("system") is not None:
            payload["system"] = kwargs["system"]
        payload["messages"] = kwargs.get("messages")
        return _to_json(payload)

    def response_text(self, response: Any) -> str | None:
        parts = [
            block.text
            for block in getattr(response, "content", None) or []
            if getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str)
        ]
        return "".join(parts) if parts else None


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _to_json(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


# --- recording -------------------------------------------------------------------


def _safe_record(record: storage.TraceRecord) -> None:
    """Write a trace; on any failure log a warning instead of raising."""
    try:
        storage.insert_trace(record)
    except Exception as exc:  # noqa: BLE001 - tracing must never break the call
        logger.warning("dvara: failed to record trace: %s: %s", type(exc).__name__, exc)


def _success_record(
    provider: _Provider,
    kwargs: Mapping[str, Any],
    response: Any,
    timestamp: str,
    latency_ms: float,
    metadata: dict[str, Any] | None,
    log_content: bool,
) -> storage.TraceRecord:
    model = getattr(response, "model", None) or kwargs.get("model")
    input_tokens, output_tokens = provider.tokens(response)
    return storage.TraceRecord(
        timestamp=timestamp,
        provider=provider.name,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=calculate_cost(model, input_tokens, output_tokens),
        latency_ms=latency_ms,
        status="success",
        metadata=metadata,
        prompt=provider.prompt(kwargs) if log_content else None,
        response=provider.response_text(response) if log_content else None,
    )


def _error_record(
    provider: _Provider,
    kwargs: Mapping[str, Any],
    exc: BaseException,
    timestamp: str,
    latency_ms: float,
    metadata: dict[str, Any] | None,
    log_content: bool,
) -> storage.TraceRecord:
    return storage.TraceRecord(
        timestamp=timestamp,
        provider=provider.name,
        model=kwargs.get("model"),
        latency_ms=latency_ms,
        status="error",
        error_type=type(exc).__name__,
        error_message=str(exc)[:_MAX_ERROR_MESSAGE],
        metadata=metadata,
        prompt=provider.prompt(kwargs) if log_content else None,
    )


def _make_traced_create(
    original: Callable[..., Any],
    provider: _Provider,
    metadata: dict[str, Any] | None,
    log_content: bool,
) -> Callable[..., Any]:
    @functools.wraps(original)
    def traced_create(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return original(*args, **kwargs)  # streaming is not traced in v0.1

        timestamp = datetime.now(timezone.utc).isoformat()
        start = time.perf_counter()
        try:
            response = original(*args, **kwargs)
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            try:
                _safe_record(
                    _error_record(provider, kwargs, exc, timestamp, latency_ms, metadata, log_content)
                )
            except Exception as inner:  # noqa: BLE001
                logger.warning("dvara: failed to build error trace: %s", inner)
            raise
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            _safe_record(
                _success_record(
                    provider, kwargs, response, timestamp, latency_ms, metadata, log_content
                )
            )
        except Exception as inner:  # noqa: BLE001
            logger.warning("dvara: failed to build trace: %s", inner)
        return response

    setattr(traced_create, _WRAPPED_MARKER, True)
    return traced_create


# --- public API ------------------------------------------------------------------


def _resolve(client: Any) -> tuple[Any, _Provider]:
    """Return (resource whose ``create`` to patch, provider adapter) for ``client``."""
    try:
        import openai
    except ImportError:
        openai = None  # type: ignore[assignment]
    try:
        import anthropic
    except ImportError:
        anthropic = None  # type: ignore[assignment]

    if openai is not None:
        if isinstance(client, openai.OpenAI):
            return client.chat.completions, _OpenAIProvider()
        if isinstance(client, openai.AsyncOpenAI):
            raise TypeError("dvara.wrap does not support async clients yet (AsyncOpenAI).")
    if anthropic is not None:
        if isinstance(client, anthropic.Anthropic):
            return client.messages, _AnthropicProvider()
        if isinstance(client, anthropic.AsyncAnthropic):
            raise TypeError("dvara.wrap does not support async clients yet (AsyncAnthropic).")
    raise TypeError(
        "dvara.wrap expects an openai.OpenAI or anthropic.Anthropic client, "
        f"got {type(client).__module__}.{type(client).__qualname__}."
    )


def wrap(
    client: ClientT,
    metadata: dict[str, Any] | None = None,
    log_content: bool = False,
) -> ClientT:
    """Return ``client`` with tracing added to its chat/message create calls.

    Traces ``client.chat.completions.create`` (OpenAI) or ``client.messages.create``
    (Anthropic). The client behaves exactly as before and returns the original
    response objects. Wrapping the same client again replaces the previous settings.

    Args:
        client: An ``openai.OpenAI`` or ``anthropic.Anthropic`` client.
        metadata: Extra key/values stored with every trace from this client.
        log_content: If True, also store prompt and response text (off by default).

    Returns:
        The same client, with tracing installed.

    Raises:
        TypeError: If ``client`` is not a supported (sync) client.
    """
    resource, provider = _resolve(client)
    original = resource.create
    while getattr(original, _WRAPPED_MARKER, False):
        original = original.__wrapped__
    resource.create = _make_traced_create(
        original, provider, dict(metadata) if metadata is not None else None, log_content
    )
    return client
