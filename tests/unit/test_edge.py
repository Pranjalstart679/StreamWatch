"""Unit tests for Phase 1: schemas, ring buffer, tracker, triggers, and async pipeline."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest
from pydantic import ValidationError

from agent.schemas import (
    BBox,
    CandidateEvent,
    Detection,
    FrameTrackState,
    IncidentReport,
    Severity,
    TrackedObject,
    TriggerType,
    Verdict,
)
from edge.pipeline import EdgePipeline, SyntheticSceneSource
from edge.ring_buffer import VideoRingBuffer
from edge.tracker import ByteTracker
from edge.triggers import TriggerEngine


def _make_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_incident_report_dismiss_requires_reason() -> None:
    with pytest.raises(ValidationError):
        IncidentReport(
            event_id="evt_1",
            verdict=Verdict.DISMISS,
            severity=Severity.LOW,
            confidence=0.9,
            summary="False alarm.",
            evidence_reasoning="Checked keyframes.",
            false_alarm_reason="   ",
        )

    valid = IncidentReport(
        event_id="evt_2",
        verdict=Verdict.DISMISS,
        severity=Severity.LOW,
        confidence=0.95,
        summary="Authorized delivery.",
        evidence_reasoning="Matched morning delivery window in site policies.",
        false_alarm_reason="Authorized morning delivery window.",
    )
    assert valid.verdict == Verdict.DISMISS


def test_ring_buffer_window_eviction_and_thread_safety() -> None:
    buf = VideoRingBuffer(max_duration_sec=10.0, buffer_fps=10.0, store_all_frames=True)
    frame = _make_frame(64, 64)

    for i in range(15):
        ts = float(i)
        state = FrameTrackState(
            frame_idx=i,
            timestamp=ts,
            width=64,
            height=64,
            tracks=[
                TrackedObject(
                    track_id=1,
                    class_id=0,
                    class_name="person",
                    bbox=BBox(x1=10, y1=10, x2=30, y2=50),
                    confidence=0.9,
                    first_seen_ts=0.0,
                    last_seen_ts=ts,
                )
            ],
        )
        buf.push(i, ts, frame, state)

    # Latest ts is 14.0 -> cutoff is 4.0, so frames 0..3 are evicted.
    window = buf.get_window(0.0, 20.0)
    assert [bf.frame_idx for bf in window] == list(range(4, 15))
    assert buf.get_nearest_frame(9.2).frame_idx == 9
    assert len(buf.get_track_history(1, start_ts=10.0, end_ts=12.0)) == 3

    errors: list[Exception] = []

    def writer() -> None:
        try:
            for j in range(15, 45):
                ts = float(j)
                st = FrameTrackState(frame_idx=j, timestamp=ts, width=64, height=64, tracks=[])
                buf.push(j, ts, frame, st)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(30):
                _ = buf.get_window(0.0, 100.0)
                _ = buf.stats()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors


def test_bytetracker_persistence_low_conf_recovery_and_velocity() -> None:
    tracker = ByteTracker(high_thresh=0.5, low_thresh=0.15, match_iou_thresh=0.25)

    t0 = tracker.update(
        [Detection(bbox=BBox(x1=100, y1=100, x2=150, y2=220), confidence=0.9, class_id=0, class_name="person")],
        timestamp=0.0,
    )
    assert len(t0) == 1
    tid = t0[0].track_id

    # Move right by 20px in 0.5s with low confidence (0.20): ByteTrack second stage keeps ID.
    t1 = tracker.update(
        [Detection(bbox=BBox(x1=120, y1=100, x2=170, y2=220), confidence=0.20, class_id=0, class_name="person")],
        timestamp=0.5,
    )
    assert len(t1) == 1
    assert t1[0].track_id == tid
    assert t1[0].velocity_px_s[0] > 0.0
    assert t1[0].speed_px_s > 0.0


def test_trigger_zone_intrusion_and_cooldown() -> None:
    engine = TriggerEngine.from_yaml("configs/zones.yaml")
    # zone_a_vault is [800..1220, 120..650], loiter_dwell_sec=3.0, cooldown=30.0.
    track = TrackedObject(
        track_id=10,
        class_id=0,
        class_name="person",
        bbox=BBox(x1=900, y1=200, x2=960, y2=380),
        confidence=0.95,
    )

    # At t=0.0 and t=2.5s (<3.0s): no event.
    assert engine.evaluate(FrameTrackState(frame_idx=0, timestamp=0.0, width=1280, height=720, tracks=[track])) == []
    assert engine.evaluate(FrameTrackState(frame_idx=25, timestamp=2.5, width=1280, height=720, tracks=[track])) == []

    # At t=3.1s (>=3.0s): fires once.
    evts = engine.evaluate(FrameTrackState(frame_idx=31, timestamp=3.1, width=1280, height=720, tracks=[track]))
    assert len(evts) == 1
    assert evts[0].trigger_type == TriggerType.ZONE_INTRUSION
    assert evts[0].zone_id == "zone_a_vault"

    # At t=10.0s (within 30s cooldown): suppressed.
    assert engine.evaluate(FrameTrackState(frame_idx=100, timestamp=10.0, width=1280, height=720, tracks=[track])) == []

    # At t=34.0s (past 30s cooldown): re-armed and fires again.
    evts_again = engine.evaluate(FrameTrackState(frame_idx=340, timestamp=34.0, width=1280, height=720, tracks=[track]))
    assert len(evts_again) == 1


def test_trigger_unattended_object() -> None:
    engine = TriggerEngine.from_yaml("configs/zones.yaml")
    bag = TrackedObject(
        track_id=20,
        class_id=24,
        class_name="backpack",
        bbox=BBox(x1=300, y1=400, x2=350, y2=450),
        confidence=0.9,
    )
    owner = TrackedObject(
        track_id=21,
        class_id=0,
        class_name="person",
        bbox=BBox(x1=250, y1=320, x2=310, y2=470),
        confidence=0.95,
    )

    # Owner stands nearby for 6 seconds: must NOT fire.
    for sec in range(7):
        evts = engine.evaluate(
            FrameTrackState(frame_idx=sec, timestamp=float(sec), width=1280, height=720, tracks=[bag, owner])
        )
        assert evts == []

    # Owner walks away (>180px): timer starts at t=7.0, fires at t=12.0 (>=5.0s).
    assert engine.evaluate(FrameTrackState(frame_idx=7, timestamp=7.0, width=1280, height=720, tracks=[bag])) == []
    assert engine.evaluate(FrameTrackState(frame_idx=11, timestamp=11.0, width=1280, height=720, tracks=[bag])) == []
    evts = engine.evaluate(FrameTrackState(frame_idx=12, timestamp=12.0, width=1280, height=720, tracks=[bag]))
    assert len(evts) == 1
    assert evts[0].trigger_type == TriggerType.UNATTENDED_OBJECT
    assert evts[0].zone_id == "zone_b_lobby"


def test_trigger_fall_anomaly() -> None:
    engine = TriggerEngine.from_yaml("configs/zones.yaml")
    upright = TrackedObject(
        track_id=30,
        class_id=0,
        class_name="person",
        bbox=BBox(x1=400, y1=250, x2=460, y2=430),
        confidence=0.92,
        speed_px_s=15.0,
    )
    fallen = TrackedObject(
        track_id=30,
        class_id=0,
        class_name="person",
        bbox=BBox(x1=380, y1=380, x2=540, y2=440),
        confidence=0.90,
        speed_px_s=4.0,
    )

    assert engine.evaluate(FrameTrackState(frame_idx=0, timestamp=0.0, width=1280, height=720, tracks=[upright])) == []
    assert engine.evaluate(FrameTrackState(frame_idx=1, timestamp=0.5, width=1280, height=720, tracks=[fallen])) == []
    evts = engine.evaluate(FrameTrackState(frame_idx=2, timestamp=1.6, width=1280, height=720, tracks=[fallen]))
    assert len(evts) == 1
    assert evts[0].trigger_type == TriggerType.FALL_ANOMALY


def test_trigger_near_miss_proximity() -> None:
    engine = TriggerEngine.from_yaml("configs/zones.yaml")
    person = TrackedObject(
        track_id=40,
        class_id=0,
        class_name="person",
        bbox=BBox(x1=500, y1=300, x2=540, y2=420),
        confidence=0.92,
        velocity_px_s=(0.0, 0.0),
        speed_px_s=0.0,
    )
    car = TrackedObject(
        track_id=41,
        class_id=2,
        class_name="car",
        bbox=BBox(x1=620, y1=310, x2=740, y2=410),
        confidence=0.95,
        velocity_px_s=(-140.0, 0.0),
        speed_px_s=140.0,
    )
    evts = engine.evaluate(
        FrameTrackState(frame_idx=0, timestamp=1.0, width=1280, height=720, tracks=[person, car])
    )
    assert len(evts) == 1
    assert evts[0].trigger_type == TriggerType.NEAR_MISS_PROXIMITY
    assert evts[0].secondary_track_id == 41


@pytest.mark.asyncio
async def test_edge_pipeline_async_synthetic_scene() -> None:
    scene = SyntheticSceneSource(fps=10.0, duration_sec=16.0)
    pipeline = EdgePipeline(
        detector=scene.make_detector(),
        tracker=ByteTracker(),
        ring_buffer=VideoRingBuffer(max_duration_sec=60.0, buffer_fps=5.0),
        trigger_engine=TriggerEngine.from_yaml("configs/zones.yaml"),
    )
    queue: asyncio.Queue[CandidateEvent] = asyncio.Queue()
    summary = await pipeline.run_source(iter(scene), event_queue=queue)

    assert summary["frames_processed"] == 160
    assert summary["events_emitted"] >= 3

    emitted_types: set[TriggerType] = set()
    while not queue.empty():
        evt = await queue.get()
        emitted_types.add(evt.trigger_type)

    assert TriggerType.ZONE_INTRUSION in emitted_types
    assert TriggerType.UNATTENDED_OBJECT in emitted_types
    assert TriggerType.FALL_ANOMALY in emitted_types
