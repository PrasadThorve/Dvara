"""The ``dvara`` command-line interface."""

from __future__ import annotations

import socket
import threading
import webbrowser
from datetime import datetime
from enum import Enum
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dvara import storage

app = typer.Typer(
    help="Dvara: trace, cost-track and inspect your LLM calls.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

NONE = "—"


class Status(str, Enum):
    """Trace status filter."""

    success = "success"
    error = "error"


# --- formatting --------------------------------------------------------------------


def fmt_cost(value: float | None) -> str:
    """Format a USD cost: 6 decimals below one cent, 4 below a dollar, 2 otherwise."""
    if value is None:
        return NONE
    if abs(value) < 0.01:
        return f"${value:.6f}"
    if abs(value) < 1:
        return f"${value:.4f}"
    return f"${value:,.2f}"


def fmt_latency(ms: float | None) -> str:
    """Format a latency in ms as ``845 ms`` or ``2.3 s``."""
    if ms is None:
        return NONE
    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"


def fmt_int(value: int | None) -> str:
    """Format an integer with thousands separators."""
    return NONE if value is None else f"{value:,}"


def fmt_time(iso: str | None) -> str:
    """Format a stored UTC ISO timestamp in local time."""
    if not iso:
        return NONE
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return iso


def fmt_pct(value: float) -> str:
    """Format a 0–1 ratio as a percentage."""
    return f"{value * 100:.1f}%"


def _status_text(status: str | None) -> str:
    color = "green" if status == "success" else "red"
    return f"[{color}]{status or NONE}[/{color}]"


# --- commands ----------------------------------------------------------------------


def _version_callback(value: bool) -> None:
    if value:
        from dvara import __version__

        console.print(f"dvara {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Dvara: trace, cost-track and inspect your LLM calls."""


@app.command()
def logs(
    limit: int = typer.Option(20, "--limit", "-n", min=1, help="Number of traces to show."),
    model: Optional[str] = typer.Option(None, "--model", help="Only show this model."),
    status: Optional[Status] = typer.Option(None, "--status", help="Only show this status."),
) -> None:
    """Show the most recent traces."""
    traces = storage.get_traces(
        limit=limit, model=model, status=status.value if status else None
    )
    if not traces:
        filtered = model is not None or status is not None
        console.print(
            "No traces match these filters."
            if filtered
            else "No traces yet — wrap a client with [bold]dvara.wrap(...)[/bold]."
        )
        return

    table = Table(title=f"Last {len(traces)} traces", title_justify="left")
    table.add_column("Time", no_wrap=True)
    table.add_column("Provider")
    table.add_column("Model")
    table.add_column("In", justify="right")
    table.add_column("Out", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Status")
    table.add_column("Error")
    for t in traces:
        table.add_row(
            fmt_time(t["timestamp"]),
            t["provider"] or NONE,
            t["model"] or NONE,
            fmt_int(t["input_tokens"]),
            fmt_int(t["output_tokens"]),
            fmt_cost(t["cost_usd"]),
            fmt_latency(t["latency_ms"]),
            _status_text(t["status"]),
            t["error_type"] or "",
        )
    console.print(table)


def _summary(totals: dict[str, Any]) -> str:
    lines = [
        f"[bold]Calls[/bold]        {fmt_int(totals['calls'])}"
        f"  ({fmt_int(totals['errors'])} errors, {fmt_pct(totals['error_rate'])})",
        f"[bold]Tokens[/bold]       {fmt_int(totals['total_tokens'])}"
        f"  (in {fmt_int(totals['input_tokens'])} / out {fmt_int(totals['output_tokens'])})",
        f"[bold]Cost[/bold]         {fmt_cost(totals['cost_usd'])}",
        f"[bold]Avg latency[/bold]  {fmt_latency(totals['avg_latency_ms'])}",
    ]
    return "\n".join(lines)


@app.command()
def stats(
    model: Optional[str] = typer.Option(None, "--model", help="Only include this model."),
) -> None:
    """Show totals and per-model breakdown."""
    data = storage.get_stats(model=model)
    totals = data["totals"]
    if totals["calls"] == 0:
        console.print(
            "No traces match this model." if model else "No traces yet — nothing to summarize."
        )
        return

    console.print(Panel(_summary(totals), title="Dvara stats", expand=False))
    console.print(f"[dim]Database: {storage.get_db_path()}[/dim]")

    table = Table(title="By model", title_justify="left")
    table.add_column("Model")
    table.add_column("Calls", justify="right")
    table.add_column("Errors", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Avg latency", justify="right")
    for row in data["by_model"]:
        priced_calls = row["calls"] - row["errors"] - row["unknown_cost_calls"]
        cost = fmt_cost(row["cost_usd"]) if priced_calls > 0 else NONE
        if row["unknown_cost_calls"]:
            cost += "*"
        table.add_row(
            row["model"] or NONE,
            fmt_int(row["calls"]),
            fmt_int(row["errors"]),
            fmt_int(row["total_tokens"]),
            cost,
            fmt_latency(row["avg_latency_ms"]),
        )
    console.print(table)

    if totals["unknown_cost_calls"]:
        console.print(
            f"* {fmt_int(totals['unknown_cost_calls'])} call(s) have no known price and are "
            "not included in cost. Add prices with [bold]dvara.set_price(...)[/bold]."
        )


@app.command()
def clear(
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation."),
) -> None:
    """Delete all traces."""
    count = storage.count_traces()
    path = storage.get_db_path()
    if count == 0:
        console.print(f"No traces to delete in {path}.")
        return
    if not yes and not typer.confirm(f"Delete all {count:,} traces from {path}?"):
        console.print("Aborted — nothing was deleted.")
        raise typer.Exit(1)
    deleted = storage.clear_traces()
    console.print(f"Deleted {deleted:,} traces.")


UI_HOST = "127.0.0.1"  # local only - never 0.0.0.0


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((UI_HOST, port))
        except OSError:
            return False
    return True


@app.command()
def ui(
    port: int = typer.Option(4000, "--port", min=1, max=65535, help="Port to listen on."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open a browser."),
) -> None:
    """Start the local dashboard (http://127.0.0.1:4000)."""
    try:
        import uvicorn

        from dvara.ui.server import create_app
    except ImportError:
        console.print(
            "The dashboard needs the optional UI dependencies. Install them with:\n\n"
            '    [bold]pip install "dvara-ai\\[ui]"[/bold]'
        )
        raise typer.Exit(1)

    if not _port_available(port):
        console.print(
            f"[red]Port {port} is already in use.[/red] Try another one, "
            f"e.g. [bold]dvara ui --port {port + 1}[/bold]"
        )
        raise typer.Exit(1)

    url = f"http://{UI_HOST}:{port}"
    console.print(f"Dvara dashboard running at [bold]{url}[/bold]")
    console.print(f"[dim]Database: {storage.get_db_path()} — press Ctrl+C to stop[/dim]")
    if not no_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    uvicorn.run(create_app(), host=UI_HOST, port=port, log_level="warning")
