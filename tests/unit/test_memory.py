"""Unit tests for Phase 3: SQLite metadata DB, Qdrant vector index, and Ask-Your-Video."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from agent.schemas import (
    BBox,
    CandidateEvent,
    EvidenceArtifact,
    IncidentReport,
    InvestigatedIncident,
    Severity,
    ToolStep,
    TriggerType,
    Verdict,
)
from memory.ask_agent import EpisodicMemoryService, parse_query_filters
from memory.metadata_db import IncidentMetadataDB
from memory.vector_index import EpisodicVectorIndex


def _make_incident(
    event_id: str,
    zone_id: str,
    trigger_type: TriggerType,
    verdict: Verdict,
    severity: Severity,
    summary: str,
    ts: float,
    classes: list[str],
    image_path: str | None = None,
) -> InvestigatedIncident:
    artifacts = (
        [
            EvidenceArtifact(
                artifact_id=f"art_{event_id}",
                event_id=event_id,
                kind="zoom_crop",
                file_path=image_path,
                frame_idx=10,
                timestamp=ts,
            )
        ]
        if image_path
        else []
    )
    return InvestigatedIncident(
        event=CandidateEvent(
            event_id=event_id,
            trigger_type=trigger_type,
            timestamp=ts,
            timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
            frame_idx=10,
            zone_id=zone_id,
            primary_track_id=1,
            detected_classes=classes,
            trigger_reason=summary,
            snapshot_bbox=BBox(x1=100, y1=100, x2=200, y2=200),
        ),
        report=IncidentReport(
            event_id=event_id,
            verdict=verdict,
            severity=severity,
            confidence=0.91,
            summary=summary,
            evidence_reasoning="Verified via zoom_crop_track and kinematics.",
            false_alarm_reason="Authorized schedule." if verdict == Verdict.DISMISS else None,
            tags=[zone_id, trigger_type.value, *classes],
        ),
        tool_steps=[
            ToolStep(
                step_index=0,
                tool_name="zoom_crop_track",
                arguments={"event_id": event_id, "track_id": 1},
                result_summary="dominant_color=orange",
                artifacts_created=[image_path] if image_path else [],
                latency_ms=2.5,
            )
        ],
        artifacts=artifacts,
        clip_path=f"data/clips/{event_id}.mp4",
        investigation_latency_ms=12.4,
        vlm_provider="mock",
    )


def test_parse_query_filters() -> None:
    filters = parse_query_filters("Show escalated critical incidents in Zone A vault")
    assert filters["zone_id"] == "zone_a_vault"
    assert filters["verdict"] == "ESCALATE"
    assert filters["severity"] == "critical"


def test_sqlite_qdrant_and_ask_your_video(tmp_path: Path) -> None:
    crop_path = tmp_path / "orange_bag.jpg"
    orange_img = np.full((120, 120, 3), (0, 140, 255), dtype=np.uint8)
    cv2.imwrite(str(crop_path), orange_img)

    db = IncidentMetadataDB(tmp_path / "streamwatch.db")
    vec = EpisodicVectorIndex(qdrant_path=tmp_path / "qdrant")
    service = EpisodicMemoryService(metadata_db=db, vector_index=vec)

    try:
        inc1 = _make_incident(
            event_id="evt_bag_lobby",
            zone_id="zone_b_lobby",
            trigger_type=TriggerType.UNATTENDED_OBJECT,
            verdict=Verdict.ESCALATE,
            severity=Severity.HIGH,
            summary="Unattended backpack left in lobby for 8 seconds.",
            ts=1_700_000_100.0,
            classes=["backpack"],
            image_path=str(crop_path),
        )
        inc2 = _make_incident(
            event_id="evt_vault_patrol",
            zone_id="zone_a_vault",
            trigger_type=TriggerType.ZONE_INTRUSION,
            verdict=Verdict.DISMISS,
            severity=Severity.LOW,
            summary="Authorized security patrol entered vault.",
            ts=1_700_000_200.0,
            classes=["person"],
        )

        service.index_incident(inc1)
        service.index_incident(inc2)

        assert db.count_incidents() == 2
        loaded = db.get_incident("evt_bag_lobby")
        assert loaded is not None
        assert len(loaded.tool_steps) == 1
        assert loaded.tool_steps[0].tool_name == "zoom_crop_track"

        resp_bag = service.ask("Show unattended backpack in the lobby")
        assert resp_bag.citations
        assert resp_bag.citations[0].event_id == "evt_bag_lobby"
        assert resp_bag.citations[0].clip_path == "data/clips/evt_bag_lobby.mp4"
        assert resp_bag.visual_reinspection_used is False

        resp_color = service.ask("What color was the unattended backpack in lobby?")
        assert resp_color.visual_reinspection_used is True
        assert "orange" in resp_color.answer.lower()
        assert resp_color.citations[0].event_id == "evt_bag_lobby"
    finally:
        service.close()
