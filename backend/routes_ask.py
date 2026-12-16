"""Ask-Your-Video natural-language episodic search endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter(tags=["ask"])


class AskVideoRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    start_ts: float | None = None
    end_ts: float | None = None


@router.post("/api/ask")
async def ask_video(body: AskVideoRequest, request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    response = runtime.memory_service.ask(
        query=body.query,
        top_k=body.top_k,
        start_ts=body.start_ts,
        end_ts=body.end_ts,
    )
    payload = response.model_dump()
    for cit in payload["citations"]:
        clip_path = cit.get("clip_path")
        thumb_path = cit.get("thumbnail_path")
        cit["clip_url"] = (
            f"/api/clips/{Path(clip_path).name}" if clip_path else None
        )
        cit["thumbnail_url"] = (
            f"/api/artifacts/{Path(thumb_path).name}" if thumb_path else None
        )
    return payload
