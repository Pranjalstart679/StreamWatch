"""FastAPI application factory, lifespan management, and route registration."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes_ask import router as ask_router
from backend.routes_incidents import router as incidents_router
from backend.routes_stream import router as stream_router
from backend.runtime import StreamWatchRuntime


def create_app(
    data_dir: str | Path | None = None,
    autostart: bool | None = None,
) -> FastAPI:
    """Create and configure the StreamWatch FastAPI application."""
    resolved_data = data_dir or os.getenv("STREAMWATCH_DATA_DIR", "data")
    resolved_autostart = (
        autostart
        if autostart is not None
        else os.getenv("STREAMWATCH_AUTOSTART", "1") == "1"
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        runtime = StreamWatchRuntime(
            data_dir=resolved_data,
            autostart=resolved_autostart,
        )
        app_instance.state.runtime = runtime
        runtime.start_background_loop()
        try:
            yield
        finally:
            await runtime.stop_background_loop()
            runtime.close()

    app_instance = FastAPI(
        title="StreamWatch API",
        version="0.1.0",
        description="Event-Gated Multimodal Video Investigator and Episodic Video Memory",
        lifespan=lifespan,
    )
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app_instance.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app_instance.include_router(stream_router)
    app_instance.include_router(incidents_router)
    app_instance.include_router(ask_router)
    return app_instance


app = create_app()
