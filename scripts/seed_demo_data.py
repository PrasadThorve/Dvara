"""Insert fake traces so the dashboard can be built and tested offline.

Usage:
    uv run python scripts/seed_demo_data.py [--count 300] [--days 14] [--seed 42] [--clear]

Writes to the normal Dvara DB (``~/.dvara/traces.db``) unless ``DVARA_DB_PATH`` is set.
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone

from dvara import pricing, storage
from dvara.storage import TraceRecord

# (provider, model, weight, typical input tokens, typical output tokens, median latency ms)
MODELS: list[tuple[str, str, int, int, int, float]] = [
    ("openai", "gpt-4o-mini-2024-07-18", 30, 900, 250, 700),
    ("openai", "gpt-4o-2024-08-06", 12, 1500, 400, 1600),
    ("openai", "gpt-5-mini", 10, 1200, 500, 1300),
    ("openai", "gpt-6.2-sol", 6, 2500, 800, 2400),
    ("anthropic", "claude-haiku-5-5", 18, 1100, 300, 650),
    ("anthropic", "claude-sonnet-5-5", 12, 2200, 700, 2100),
    ("anthropic", "claude-opus-5-5", 5, 4000, 1200, 4200),
    ("openai", "my-finetuned-model", 3, 800, 200, 900),  # no known price
]

ERRORS: list[tuple[str, str]] = [
    ("RateLimitError", "Error code: 429 - Rate limit reached for requests"),
    ("APITimeoutError", "Request timed out."),
    ("BadRequestError", "Error code: 400 - max_tokens is too large for this model"),
    ("InternalServerError", "Error code: 500 - The server had an error processing your request"),
    ("AuthenticationError", "Error code: 401 - Invalid API key provided"),
]

FEATURES = ["chat", "summarize", "classify", "extract", "search"]
USERS = [f"user_{i:03d}" for i in range(1, 25)]
PROMPTS = [
    ("Summarize this support ticket in two sentences.", "The customer can't log in after resetting their password."),
    ("Classify the sentiment of: 'Great product, slow delivery.'", "mixed"),
    ("Extract the invoice total from the text below.", "$1,284.50"),
    ("Write a friendly reply thanking the user for their feedback.", "Thanks so much for taking the time to share this!"),
]


def _random_timestamp(rng: random.Random, now: datetime, days: int) -> datetime:
    # Half the traffic in the last 48 hours so the hourly chart has something to show.
    if rng.random() < 0.5:
        return now - timedelta(seconds=rng.uniform(0, min(days, 2) * 86_400))
    return now - timedelta(seconds=rng.uniform(0, days * 86_400))


def make_trace(rng: random.Random, now: datetime, days: int) -> TraceRecord:
    """Build one realistic-looking fake trace."""
    provider, model, _, in_typ, out_typ, latency_typ = rng.choices(
        MODELS, weights=[m[2] for m in MODELS]
    )[0]
    timestamp = _random_timestamp(rng, now, days).isoformat()
    metadata = {"feature": rng.choice(FEATURES), "user": rng.choice(USERS), "env": "demo"}
    latency = latency_typ * rng.lognormvariate(0, 0.45)

    if rng.random() < 0.06:
        error_type, message = rng.choice(ERRORS)
        return TraceRecord(
            timestamp=timestamp, provider=provider, model=model.split("-20")[0],
            latency_ms=round(latency * 0.3, 1), status="error",
            error_type=error_type, error_message=message, metadata=metadata,
        )

    input_tokens = max(1, int(in_typ * rng.lognormvariate(0, 0.5)))
    output_tokens = max(1, int(out_typ * rng.lognormvariate(0, 0.5)))
    prompt = response = None
    if rng.random() < 0.25:
        question, answer = rng.choice(PROMPTS)
        prompt = f'[{{"role": "user", "content": "{question}"}}]'
        response = answer
    return TraceRecord(
        timestamp=timestamp, provider=provider, model=model,
        input_tokens=input_tokens, output_tokens=output_tokens,
        cost_usd=pricing.calculate_cost(model, input_tokens, output_tokens),
        latency_ms=round(latency, 1), status="success", metadata=metadata,
        prompt=prompt, response=response,
    )


def main(argv: list[str] | None = None) -> int:
    """Seed the trace DB with fake data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=300, help="number of traces (default 300)")
    parser.add_argument("--days", type=int, default=14, help="spread over the last N days (default 14)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--clear", action="store_true", help="delete existing traces first")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    now = datetime.now(timezone.utc)
    if args.clear:
        storage.clear_traces()
    for _ in range(args.count):
        storage.insert_trace(make_trace(rng, now, args.days))
    print(f"Inserted {args.count} demo traces into {storage.get_db_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
