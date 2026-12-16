"""Unit tests for Phase 2: tools, MockVLM, LangGraph investigator, and async worker."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from agent.investigator_graph import InvestigatorAgent
from agent.schemas import (
    BBox,
    CandidateEvent,
    FrameTrackState,
    IncidentReport,
    Severity,
    TrackedObject,
    TriggerType,
    VLMDecisionTurn,
    VLMToolCall,
    Verdict,
)
from agent.tools import InvestigatorToolbox
from agent.vlm_client import BaseVLMClient, MockVLM
from agent.worker import InvestigationWorker
from edge.ring_buffer import VideoRingBuffer
from memory.clip_store import ClipStore


def _populate_ring_buffer(
    buf: VideoRingBuffer,
    base_ts: float,
    track_id: int = 7,
    color_bgr: tuple[int, int, int] = (0, 140, 255),
) -> None:
    for i in range(25):
        ts = base_ts + i * 0.5
        frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
        frame[250:430, 880:960] = color_bgr
        state = FrameTrackState(
            frame_idx=i,
            timestamp=ts,
            width=1280,
            height=720,
            tracks=[
                TrackedObject(
                    track_id=track_id,
                    class_id=0,
                    class_name="person",
                    bbox=BBox(x1=880, y1=250, x2=960, y2=430),
                    confidence=0.92,
                    speed_px_s=12.0,
                    first_seen_ts=base_ts,
                    last_seen_ts=ts,
                )
            ],
        )
        buf.push(i, ts, frame, state)


def test_toolbox_all_five_tools_and_artifacts(tmp_path: Path) -> None:
    # Monday 02:30 UTC -> active Nightly Security Patrol window in zone_a_vault.
    ts = datetime(2026, 12, 14, 2, 30, 0, tzinfo=timezone.utc).timestamp()
    buf = VideoRingBuffer(max_duration_sec=60.0, store_all_frames=True)
    _populate_ring_buffer(buf, base_ts=ts - 10.0, track_id=7)

    clip_store = ClipStore(base_dir=tmp_path)
    toolbox = InvestigatorToolbox(ring_buffer=buf, clip_store=clip_store)
    event = CandidateEvent(
        event_id="evt_test_zone",
        trigger_type=TriggerType.ZONE_INTRUSION,
        timestamp=ts,
        timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
        frame_idx=20,
        zone_id="zone_a_vault",
        primary_track_id=7,
        detected_classes=["person"],
        trigger_reason="Person in zone_a_vault",
        snapshot_bbox=BBox(x1=880, y1=250, x2=960, y2=430),
    )
    toolbox.register_event(event)

    step0, res0, arts0 = toolbox.execute_tool(
        "sample_key_frames", {"event_id": event.event_id, "n_frames": 3}, step_index=0
    )
    assert res0["sampled_count"] == 3
    assert len(arts0) == 3
    assert all(Path(a.file_path).exists() for a in arts0)
    assert step0.latency_ms >= 0.0

    _, res1, arts1 = toolbox.execute_tool(
        "zoom_crop_track", {"event_id": event.event_id, "track_id": 7}, step_index=1
    )
    assert res1["found"] is True
    assert res1["dominant_color"] == "orange"
    assert Path(arts1[0].file_path).exists()

    _, res2, arts2 = toolbox.execute_tool(
        "rewind_context", {"event_id": event.event_id, "seconds_before": 10.0, "n_frames": 3}, step_index=2
    )
    assert res2["person_present_earlier"] is True
    assert len(arts2) == 3

    _, res3, _ = toolbox.execute_tool(
        "get_track_kinematics", {"event_id": event.event_id, "track_id": 7}, step_index=3
    )
    assert res3["dwell_sec"] >= 10.0
    assert res3["sample_count"] == 25

    _, res4, _ = toolbox.execute_tool(
        "check_site_policy",
        {"zone_id": "zone_a_vault", "timestamp_iso": event.timestamp_iso},
        step_index=4,
    )
    assert res4["authorized_window_active"] is True
    assert "Nightly Security Patrol" in res4["matching_windows"]


def test_investigator_agent_authorized_dismiss_and_escalate(tmp_path: Path) -> None:
    buf = VideoRingBuffer(max_duration_sec=60.0, store_all_frames=True)
    # 02:30 UTC -> authorized patrol -> DISMISS
    ts_patrol = datetime(2026, 12, 14, 2, 30, 0, tzinfo=timezone.utc).timestamp()
    _populate_ring_buffer(buf, base_ts=ts_patrol - 5.0, track_id=1)

    toolbox = InvestigatorToolbox(ring_buffer=buf, clip_store=ClipStore(tmp_path))
    agent = InvestigatorAgent(toolbox=toolbox, vlm_client=MockVLM(), max_steps=4)

    patrol_evt = CandidateEvent(
        event_id="evt_patrol",
        trigger_type=TriggerType.ZONE_INTRUSION,
        timestamp=ts_patrol,
        timestamp_iso=datetime.fromtimestamp(ts_patrol, tz=timezone.utc).isoformat(),
        frame_idx=10,
        zone_id="zone_a_vault",
        primary_track_id=1,
        detected_classes=["person"],
        trigger_reason="Person in vault",
        snapshot_bbox=BBox(x1=880, y1=250, x2=960, y2=430),
    )
    inc_patrol = agent.investigate(patrol_evt)
    assert inc_patrol.report.verdict == Verdict.DISMISS
    assert inc_patrol.report.false_alarm_reason
    assert len(inc_patrol.tool_steps) >= 2
    assert inc_patrol.clip_path is not None and Path(inc_patrol.clip_path).exists()

    # 14:30 UTC -> unauthorized -> ESCALATE
    buf2 = VideoRingBuffer(max_duration_sec=60.0, store_all_frames=True)
    ts_unauth = datetime(2026, 12, 14, 14, 30, 0, tzinfo=timezone.utc).timestamp()
    _populate_ring_buffer(buf2, base_ts=ts_unauth - 5.0, track_id=2)
    agent2 = InvestigatorAgent(
        toolbox=InvestigatorToolbox(ring_buffer=buf2, clip_store=ClipStore(tmp_path / "b")),
        vlm_client=MockVLM(),
        max_steps=4,
    )
    unauth_evt = CandidateEvent(
        event_id="evt_intruder",
        trigger_type=TriggerType.ZONE_INTRUSION,
        timestamp=ts_unauth,
        timestamp_iso=datetime.fromtimestamp(ts_unauth, tz=timezone.utc).isoformat(),
        frame_idx=10,
        zone_id="zone_a_vault",
        primary_track_id=2,
        detected_classes=["person"],
        trigger_reason="Person in vault outside patrol hours",
        snapshot_bbox=BBox(x1=880, y1=250, x2=960, y2=430),
    )
    inc_unauth = agent2.investigate(unauth_evt)
    assert inc_unauth.report.verdict == Verdict.ESCALATE
    assert inc_unauth.report.severity == Severity.HIGH


def test_investigator_max_steps_guardrail(tmp_path: Path) -> None:
    class _LoopingVLM(BaseVLMClient):
        provider_name = "looping_mock"

        def decide_next_step(self, event, tool_steps, tool_results, image_paths, remaining_steps):
            del tool_steps, tool_results, image_paths, remaining_steps
            return VLMDecisionTurn(
                action="call_tools",
                tool_calls=[
                    VLMToolCall(
                        tool_name="get_track_kinematics",
                        arguments={"event_id": event.event_id, "track_id": event.primary_track_id},
                    )
                ],
            )

        def answer_visual_question(self, question, image_paths, context_text):
            return "unused"

    ts = 1_700_000_010.0
    buf = VideoRingBuffer(max_duration_sec=60.0, store_all_frames=True)
    _populate_ring_buffer(buf, base_ts=ts - 5.0, track_id=9)
    agent = InvestigatorAgent(
        toolbox=InvestigatorToolbox(ring_buffer=buf, clip_store=ClipStore(tmp_path)),
        vlm_client=_LoopingVLM(),
        max_steps=2,
    )
    evt = CandidateEvent(
        event_id="evt_budget",
        trigger_type=TriggerType.FALL_ANOMALY,
        timestamp=ts,
        timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
        frame_idx=5,
        zone_id="zone_b_lobby",
        primary_track_id=9,
        detected_classes=["person"],
        trigger_reason="Fall detected",
        snapshot_bbox=BBox(x1=880, y1=250, x2=960, y2=430),
    )
    incident = agent.investigate(evt, export_clip=False)
    assert len(incident.tool_steps) == 2
    assert incident.report.verdict == Verdict.WATCH


@pytest.mark.asyncio
async def test_investigation_worker_drains_queue(tmp_path: Path) -> None:
    ts = 1_700_000_020.0
    buf = VideoRingBuffer(max_duration_sec=60.0, store_all_frames=True)
    _populate_ring_buffer(buf, base_ts=ts - 5.0, track_id=3)
    agent = InvestigatorAgent(
        toolbox=InvestigatorToolbox(ring_buffer=buf, clip_store=ClipStore(tmp_path)),
        vlm_client=MockVLM(),
    )
    queue: asyncio.Queue[CandidateEvent] = asyncio.Queue()
    await queue.put(
        CandidateEvent(
            event_id="evt_q1",
            trigger_type=TriggerType.UNATTENDED_OBJECT,
            timestamp=ts,
            timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
            frame_idx=10,
            zone_id="zone_b_lobby",
            primary_track_id=3,
            detected_classes=["backpack"],
            trigger_reason="Unattended backpack",
            snapshot_bbox=BBox(x1=880, y1=250, x2=960, y2=430),
        )
    )
    worker = InvestigationWorker(agent=agent, queue=queue)
    results = await worker.drain()
    assert len(results) == 1
    assert results[0].event.event_id == "evt_q1"
    assert isinstance(results[0].report, IncidentReport)
