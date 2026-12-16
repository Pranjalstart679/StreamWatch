"""Incident feed, agent trace inspection, simulation, and media serving routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent.schemas import InvestigatedIncident

router = APIRouter(tags=["incidents"])


class SimulateBurstRequest(BaseModel):
    num_frames: int = 160
    fps: float = 10.0


def _serialize_incident(incident: InvestigatedIncident) -> dict[str, Any]:
    data = incident.model_dump()
    clip_name = Path(incident.clip_path).name if incident.clip_path else None
    data["clip_url"] = f"/api/clips/{clip_name}" if clip_name else None
    data["artifact_urls"] = [
        {
            "artifact_id": art.artifact_id,
            "kind": art.kind,
            "description": art.description,
            "url": f"/api/artifacts/{Path(art.file_path).name}",
        }
        for art in incident.artifacts
    ]
    return data


@router.get("/api/incidents")
async def list_incidents(
    request: Request,
    zone_id: str | None = Query(default=None),
    verdict: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    runtime = request.app.state.runtime
    items = runtime.metadata_db.list_incidents(
        zone_id=zone_id,
        verdict=verdict,
        severity=severity,
        limit=limit,
    )
    return {
        "count": len(items),
        "incidents": [_serialize_incident(item) for item in items],
    }


@router.get("/api/incidents/{event_id}")
async def get_incident(event_id: str, request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    item = runtime.metadata_db.get_incident(event_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Incident {event_id} not found")
    return _serialize_incident(item)


@router.post("/api/incidents/simulate")
async def simulate_incident_burst(
    request: Request,
    body: SimulateBurstRequest | None = None,
) -> dict[str, Any]:
    runtime = request.app.state.runtime
    req = body or SimulateBurstRequest()
    created = await asyncio.to_thread(
        runtime.step_synthetic_burst, req.num_frames, req.fps
    )
    return {
        "created_count": len(created),
        "incidents": [_serialize_incident(item) for item in created],
        "telemetry": runtime.get_telemetry(),
    }


def _safe_media_path(base_dir: Path, filename: str) -> Path:
    if Path(filename).name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    target = (base_dir / filename).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return target


@router.get("/api/clips/{filename}")
async def serve_clip(filename: str, request: Request) -> FileResponse:
    runtime = request.app.state.runtime
    path = _safe_media_path(runtime.clip_store.clips_dir, filename)
    return FileResponse(path, media_type="video/mp4", filename=filename)


@router.get("/api/artifacts/{filename}")
async def serve_artifact(filename: str, request: Request) -> FileResponse:
    runtime = request.app.state.runtime
    path = _safe_media_path(runtime.clip_store.artifacts_dir, filename)
    return FileResponse(path, media_type="image/jpeg", filename=filename)
