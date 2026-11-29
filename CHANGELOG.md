# Changelog

All notable changes to Dvara are recorded here. Versions follow
[Semantic Versioning](https://semver.org/); before 1.0, minor versions may change the API.

## 0.1.0 (unreleased)

First release: tracing, cost tracking and a local dashboard.

### Added
- `dvara.wrap(client, metadata=None, log_content=False)` traces
  `openai.OpenAI.chat.completions.create` and `anthropic.Anthropic.messages.create`.
  Responses are returned unchanged; API errors are recorded and re-raised unchanged;
  a failed trace write only logs a warning.
- Local SQLite store at `~/.dvara/traces.db` (override with `DVARA_DB_PATH`), WAL mode,
  one reused connection. Prompt/response text is only stored with `log_content=True`.
- Cost tracking from a built-in price table for current OpenAI and Anthropic models
  (`PRICES_UPDATED = "2026-11-29"`), longest-prefix model matching, long-prompt price
  tiers, and `dvara.set_price(...)` for custom prices.
- `dvara.get_traces(limit, model, status, as_dataframe)`; pandas is optional.
- CLI: `dvara logs`, `dvara stats`, `dvara clear`, `dvara ui`.
- Local dashboard (`pip install "dvara-ai[ui]"`): summary cards, cost-over-time and
  cost-by-model charts, filterable traces table with a details view, 5-second
  auto-refresh, dark mode. Binds to 127.0.0.1 only, read-only, works offline.
- Measured overhead: about 27 µs per call (Apple M5, Python 3.12).

### Known limitations
- Streaming (`stream=True`) calls pass through untraced.
- Async clients are not supported.
- `client.with_options(...)` and `.with_raw_response` are not traced.
- Prompt-cache, batch, fast-mode and data-residency pricing are not modelled.
