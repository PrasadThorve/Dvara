"""FastAPI app and read-only API endpoints for the local dashboard.

Needs the optional ``ui`` extra (``pip install "dvara-ai[ui]"``); this module is
only imported by ``dvara ui`` after checking that FastAPI is installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dvara import __version__, storage

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]


def create_app() -> FastAPI:
    """Build the dashboard app: the static page plus read-only JSON endpoints."""
    app = FastAPI(
        title="Dvara dashboard",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # Only answer requests addressed to localhost: blocks DNS-rebinding attacks
    # where a web page points its own hostname at 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/traces")
    def traces(
        limit: int = Query(100, ge=1, le=1000),
        model: Optional[str] = None,
        status: Optional[Literal["success", "error"]] = None,
    ) -> list[dict[str, Any]]:
        return storage.get_traces(limit=limit, model=model or None, status=status)

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        return storage.get_stats()

    @app.get("/api/timeseries")
    def timeseries(
        bucket: Literal["hour", "day"] = "hour",
    ) -> list[dict[str, Any]]:
        return storage.get_timeseries(bucket)

    return app
