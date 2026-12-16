"""Ask-Your-Video query pipeline with metadata filter routing and visual re-inspection."""

from __future__ import annotations

import re
from typing import Any

from agent.schemas import (
    AskVideoResponse,
    Citation,
    InvestigatedIncident,
    Severity,
    Verdict,
)
from agent.vlm_client import BaseVLMClient, MockVLM
from memory.metadata_db import IncidentMetadataDB
from memory.vector_index import EpisodeHit, EpisodicVectorIndex

_VISUAL_QUERY_RE = re.compile(
    r"\b(color|colour|wearing|jacket|shirt|coat|hat|holding|carrying|look like)\b",
    re.IGNORECASE,
)


def parse_query_filters(query: str) -> dict[str, Any]:
    """Extract structured zone, verdict, and severity filters from natural language."""
    q = query.lower()
    filters: dict[str, Any] = {}

    if "zone_a_vault" in q or "zone a" in q or "vault" in q:
        filters["zone_id"] = "zone_a_vault"
    elif "zone_b_lobby" in q or "zone b" in q or "lobby" in q:
        filters["zone_id"] = "zone_b_lobby"
    elif "zone_c_loading_bay" in q or "zone c" in q or "loading bay" in q:
        filters["zone_id"] = "zone_c_loading_bay"

    if "escalat" in q:
        filters["verdict"] = Verdict.ESCALATE.value
    elif "dismiss" in q or "false alarm" in q:
        filters["verdict"] = Verdict.DISMISS.value
    elif "watch" in q:
        filters["verdict"] = Verdict.WATCH.value

    if "critical" in q:
        filters["severity"] = Severity.CRITICAL.value
    elif "high" in q:
        filters["severity"] = Severity.HIGH.value

    return filters


class EpisodicMemoryService:
    """Coordinates SQLite + Qdrant indexing and Ask-Your-Video natural-language retrieval."""

    def __init__(
        self,
        metadata_db: IncidentMetadataDB,
        vector_index: EpisodicVectorIndex,
        vlm_client: BaseVLMClient | None = None,
    ) -> None:
        self.metadata_db = metadata_db
        self.vector_index = vector_index
        self.vlm_client = vlm_client or MockVLM()

    def index_incident(self, incident: InvestigatedIncident) -> None:
        """Persist an InvestigatedIncident to both SQLite and Qdrant."""
        self.metadata_db.save_incident(incident)
        self.vector_index.upsert_incident(incident)

    def ask(
        self,
        query: str,
        top_k: int = 5,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> AskVideoResponse:
        """Retrieve relevant episodes, optionally re-inspect keyframes, and return citations."""
        filters = parse_query_filters(query)
        if start_ts is not None:
            filters["start_ts"] = start_ts
        if end_ts is not None:
            filters["end_ts"] = end_ts

        hits: list[EpisodeHit] = self.vector_index.search(
            query=query,
            top_k=top_k,
            zone_id=filters.get("zone_id"),
            verdict=filters.get("verdict"),
            severity=filters.get("severity"),
            start_ts=start_ts,
            end_ts=end_ts,
        )

        # Fallback to unfiltered semantic search if strict heuristic filters returned nothing.
        if not hits and filters:
            hits = self.vector_index.search(
                query=query,
                top_k=top_k,
                start_ts=start_ts,
                end_ts=end_ts,
            )

        if not hits:
            return AskVideoResponse(
                query=query,
                answer="No matching video episodes were found in episodic memory.",
                applied_filters=filters,
                visual_reinspection_used=False,
                citations=[],
            )

        citations: list[Citation] = []
        image_paths: list[str] = []
        context_lines: list[str] = []

        for hit in hits:
            p = hit.payload
            kf_paths = list(p.get("keyframe_paths") or [])
            thumb = kf_paths[0] if kf_paths else None
            image_paths.extend(kf_paths)
            citations.append(
                Citation(
                    event_id=hit.event_id,
                    timestamp=float(p.get("timestamp", 0.0)),
                    timestamp_iso=str(p.get("timestamp_iso", "")),
                    zone_id=p.get("zone_id"),
                    verdict=Verdict(p.get("verdict", Verdict.WATCH.value)),
                    severity=Severity(p.get("severity", Severity.MEDIUM.value)),
                    summary=str(p.get("summary", "")),
                    clip_path=p.get("clip_path"),
                    thumbnail_path=thumb,
                    score=hit.score,
                )
            )
            context_lines.append(
                f"[{hit.event_id} @ {p.get('timestamp_iso')} | {p.get('zone_id')} | {p.get('verdict')}]: {p.get('summary')}"
            )

        visual_reinspection_used = False
        if _VISUAL_QUERY_RE.search(query) and image_paths:
            visual_reinspection_used = True
            answer = self.vlm_client.answer_visual_question(
                question=query,
                image_paths=image_paths,
                context_text=" ; ".join(context_lines[:2]),
            )
        else:
            top = citations[0]
            answer = (
                f"Found {len(citations)} matching episode(s). "
                f"Top match ({top.event_id}, {top.verdict.value} in {top.zone_id or 'scene'} "
                f"at {top.timestamp_iso}): {top.summary}"
            )

        return AskVideoResponse(
            query=query,
            answer=answer,
            applied_filters=filters,
            visual_reinspection_used=visual_reinspection_used,
            citations=citations,
        )

    def close(self) -> None:
        self.metadata_db.close()
        self.vector_index.close()
