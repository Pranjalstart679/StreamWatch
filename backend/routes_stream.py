"""WebSocket live annotated stream, source control, and telemetry endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

router = APIRouter(tags=["stream"])


class StreamSourceRequest(BaseModel):
    mode: str
    file_path: str | None = None


def _load_benchmark_summaries() -> dict[str, Any]:
    results_dir = Path("eval/results")
    summaries: dict[str, Any] = {}
    for name in ("edge_benchmark.json", "gating_benchmark.json", "memory_benchmark.json"):
        path = results_dir / name
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    summaries[name.removesuffix(".json")] = json.load(f)
            except Exception:
                pass
    return summaries


@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime = websocket.app.state.runtime
    try:
        while True:
            packet = await asyncio.to_thread(runtime.get_stream_packet)
            await websocket.send_json(packet)
            await asyncio.sleep(0.125)
    except WebSocketDisconnect:
        return


@router.post("/api/stream/source")
async def switch_stream_source(
    body: StreamSourceRequest, request: Request
) -> dict[str, Any]:
    runtime = request.app.state.runtime
    try:
        return runtime.set_source(mode=body.mode, file_path=body.file_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/metrics")
async def get_metrics(request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    return {
        "telemetry": runtime.get_telemetry(),
        "benchmarks": _load_benchmark_summaries(),
    }
