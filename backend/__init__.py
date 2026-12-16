"""Tier 4 FastAPI WebSocket backend and REST API routes."""

from backend.main import app, create_app
from backend.runtime import StreamWatchRuntime

__all__ = ["StreamWatchRuntime", "app", "create_app"]
