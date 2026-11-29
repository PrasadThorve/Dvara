"""SQLite storage for traces: connection, schema, inserts and queries."""

from __future__ import annotations

import atexit
import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DB_PATH_ENV = "DVARA_DB_PATH"
DEFAULT_DB_PATH = Path("~/.dvara/traces.db")
SCHEMA_VERSION = 1

COLUMNS: tuple[str, ...] = (
    "id",
    "timestamp",
    "provider",
    "model",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
    "latency_ms",
    "status",
    "error_type",
    "error_message",
    "metadata",
    "prompt",
    "response",
    "fallback_used",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id            TEXT PRIMARY KEY,
    timestamp     TEXT NOT NULL,
    provider      TEXT,
    model         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    total_tokens  INTEGER,
    cost_usd      REAL,
    latency_ms    REAL,
    status        TEXT NOT NULL,
    error_type    TEXT,
    error_message TEXT,
    metadata      TEXT,
    prompt        TEXT,
    response      TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON traces (timestamp);
CREATE INDEX IF NOT EXISTS idx_traces_model ON traces (model);
"""

_INSERT_SQL = (
    f"INSERT INTO traces ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in COLUMNS)})"
)

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_conn_path: Path | None = None


def _new_id() -> str:
    return uuid.uuid4().hex


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TraceRecord:
    """One traced LLM call, as stored in the ``traces`` table."""

    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    status: str = "success"
    error_type: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] | None = None
    prompt: str | None = None
    response: str | None = None
    fallback_used: int = 0
    id: str = field(default_factory=_new_id)
    timestamp: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if (
            self.total_tokens is None
            and self.input_tokens is not None
            and self.output_tokens is not None
        ):
            self.total_tokens = self.input_tokens + self.output_tokens


def get_db_path() -> Path:
    """Return the trace DB path: ``$DVARA_DB_PATH`` if set, else ``~/.dvara/traces.db``."""
    raw = os.environ.get(DB_PATH_ENV)
    return Path(raw).expanduser() if raw else DEFAULT_DB_PATH.expanduser()


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    if conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def get_connection() -> sqlite3.Connection:
    """Return the shared SQLite connection, opening it (and creating the schema) if needed.

    The connection is reused across calls. If ``DVARA_DB_PATH`` changes, the old
    connection is closed and a new one is opened at the new path.
    """
    global _conn, _conn_path
    path = get_db_path()
    with _lock:
        if _conn is not None and _conn_path == path:
            return _conn
        if _conn is not None:
            _conn.close()
            _conn = None
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL, fewer fsyncs
        _init_schema(conn)
        _conn, _conn_path = conn, path
        return conn


def close_connection() -> None:
    """Close the shared connection, if open."""
    global _conn, _conn_path
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn, _conn_path = None, None


atexit.register(close_connection)


def insert_trace(record: TraceRecord) -> None:
    """Write one trace. Raises on failure; callers on the request path must catch."""
    metadata = json.dumps(record.metadata, default=str) if record.metadata is not None else None
    values = tuple(
        metadata if col == "metadata" else getattr(record, col) for col in COLUMNS
    )
    conn = get_connection()
    with _lock:
        conn.execute(_INSERT_SQL, values)
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    trace = dict(row)
    raw = trace.get("metadata")
    if raw is not None:
        try:
            trace["metadata"] = json.loads(raw)
        except ValueError:
            pass  # leave unparseable text as-is
    return trace


def query_traces(
    limit: int = 100,
    model: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Return traces newest first, optionally filtered by model and status."""
    clauses: list[str] = []
    params: list[Any] = []
    if model is not None:
        clauses.append("model = ?")
        params.append(model)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT {', '.join(COLUMNS)} FROM traces{where} ORDER BY timestamp DESC, rowid DESC LIMIT ?"
    params.append(max(int(limit), 0))
    conn = get_connection()
    with _lock:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def clear_traces() -> int:
    """Delete all traces and return how many were removed."""
    conn = get_connection()
    with _lock:
        count = conn.execute("DELETE FROM traces").rowcount
        conn.commit()
    return count


def count_traces() -> int:
    """Return the number of stored traces."""
    conn = get_connection()
    with _lock:
        return int(conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0])


_STATS_SELECT = """
    COUNT(*)                                          AS calls,
    COALESCE(SUM(status = 'error'), 0)                AS errors,
    COALESCE(SUM(input_tokens), 0)                    AS input_tokens,
    COALESCE(SUM(output_tokens), 0)                   AS output_tokens,
    COALESCE(SUM(total_tokens), 0)                    AS total_tokens,
    COALESCE(SUM(cost_usd), 0.0)                      AS cost_usd,
    AVG(latency_ms)                                   AS avg_latency_ms,
    COALESCE(SUM(status = 'success' AND cost_usd IS NULL), 0) AS unknown_cost_calls
"""


def _stats_dict(row: sqlite3.Row) -> dict[str, Any]:
    stats = dict(row)
    calls = stats["calls"]
    stats["error_rate"] = stats["errors"] / calls if calls else 0.0
    return stats


def get_stats(model: str | None = None) -> dict[str, Any]:
    """Return aggregate stats: ``{"totals": {...}, "by_model": [{...}, ...]}``.

    Each stats dict has calls, errors, error_rate, input/output/total tokens,
    cost_usd (sum of known costs), avg_latency_ms (over all calls, None if no calls)
    and unknown_cost_calls (successful calls whose price is unknown).
    ``by_model`` is ordered by cost, then number of calls, highest first.
    """
    where, params = ("WHERE model = ?", [model]) if model is not None else ("", [])
    conn = get_connection()
    with _lock:
        totals = conn.execute(f"SELECT {_STATS_SELECT} FROM traces {where}", params).fetchone()
        per_model = conn.execute(
            f"SELECT model, {_STATS_SELECT} FROM traces {where} "
            "GROUP BY model ORDER BY cost_usd DESC, calls DESC, model",
            params,
        ).fetchall()
    return {"totals": _stats_dict(totals), "by_model": [_stats_dict(r) for r in per_model]}


_BUCKETS: dict[str, tuple[int, str, timedelta, int]] = {
    # bucket -> (timestamp prefix length, strftime key, step, number of buckets)
    "hour": (13, "%Y-%m-%dT%H", timedelta(hours=1), 48),
    "day": (10, "%Y-%m-%d", timedelta(days=1), 30),
}


def get_timeseries(bucket: str = "hour", now: datetime | None = None) -> list[dict[str, Any]]:
    """Return per-bucket calls, errors, cost and avg latency, oldest first.

    Covers the last 48 hours (``bucket="hour"``) or last 30 days (``bucket="day"``)
    in UTC, ending with the bucket that contains ``now``. Empty buckets are
    included with zero calls so charts get a continuous time axis.

    Raises:
        ValueError: If ``bucket`` is not "hour" or "day".
    """
    if bucket not in _BUCKETS:
        raise ValueError(f"bucket must be 'hour' or 'day', got {bucket!r}")
    prefix_len, key_fmt, step, count = _BUCKETS[bucket]
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if bucket == "hour":
        last = now.replace(minute=0, second=0, microsecond=0)
    else:
        last = now.replace(hour=0, minute=0, second=0, microsecond=0)
    first = last - step * (count - 1)

    conn = get_connection()
    with _lock:
        rows = conn.execute(
            f"SELECT substr(timestamp, 1, {prefix_len}) AS k, COUNT(*) AS calls, "
            "COALESCE(SUM(status = 'error'), 0) AS errors, "
            "COALESCE(SUM(cost_usd), 0.0) AS cost_usd, AVG(latency_ms) AS avg_latency_ms "
            "FROM traces WHERE timestamp >= ? GROUP BY k",
            [first.isoformat()],
        ).fetchall()
    by_key = {r["k"]: r for r in rows}

    series: list[dict[str, Any]] = []
    for i in range(count):
        start = first + step * i
        row = by_key.get(start.strftime(key_fmt))
        series.append(
            {
                "bucket": start.isoformat(),
                "calls": row["calls"] if row else 0,
                "errors": row["errors"] if row else 0,
                "cost_usd": row["cost_usd"] if row else 0.0,
                "avg_latency_ms": row["avg_latency_ms"] if row else None,
            }
        )
    return series


VALID_STATUSES = ("success", "error")


def get_traces(
    limit: int = 100,
    model: str | None = None,
    status: str | None = None,
    as_dataframe: bool = False,
) -> Any:
    """Return recent traces, newest first.

    Args:
        limit: Maximum number of traces to return.
        model: Only return traces for this model.
        status: Only return traces with this status ("success" or "error").
        as_dataframe: Return a pandas DataFrame instead of a list of dicts
            (requires pandas to be installed).

    Returns:
        A list of trace dicts, or a pandas DataFrame if ``as_dataframe`` is True.

    Raises:
        ValueError: If ``status`` is not "success", "error" or None.
        ImportError: If ``as_dataframe`` is True and pandas is not installed.
    """
    if status is not None and status not in VALID_STATUSES:
        raise ValueError(f"status must be 'success', 'error' or None, got {status!r}")
    pd = None
    if as_dataframe:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "as_dataframe=True requires pandas: pip install pandas"
            ) from exc
    rows = query_traces(limit=limit, model=model, status=status)
    if pd is not None:
        return pd.DataFrame(rows, columns=list(COLUMNS))
    return rows
