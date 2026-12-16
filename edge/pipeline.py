"""Async Tier 1 video ingestion pipeline and deterministic synthetic scene generator."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np

from agent.schemas import BBox, CandidateEvent, Detection, FrameTrackState
from edge.detector import BaseDetector, MockDetector
from edge.ring_buffer import VideoRingBuffer
from edge.tracker import ByteTracker
from edge.triggers import TriggerEngine


class EdgePipeline:
    """Connects detector -> tracker -> ring buffer -> trigger engine."""

    def __init__(
        self,
        detector: BaseDetector,
        tracker: ByteTracker,
        ring_buffer: VideoRingBuffer,
        trigger_engine: TriggerEngine,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.ring_buffer = ring_buffer
        self.trigger_engine = trigger_engine

    def process_frame(
        self, frame: np.ndarray, frame_idx: int, timestamp: float
    ) -> tuple[FrameTrackState, list[CandidateEvent]]:
        """Process a single BGR frame synchronously."""
        height, width = frame.shape[:2]
        detections = self.detector.detect(frame, frame_idx=frame_idx)
        tracks = self.tracker.update(detections, timestamp=timestamp)
        frame_state = FrameTrackState(
            frame_idx=frame_idx,
            timestamp=timestamp,
            width=width,
            height=height,
            tracks=tracks,
        )
        self.ring_buffer.push(
            frame_idx=frame_idx,
            timestamp=timestamp,
            frame=frame,
            track_state=frame_state,
        )
        events = self.trigger_engine.evaluate(frame_state)
        return frame_state, events

    async def run_source(
        self,
        frames_iter: Iterator[tuple[int, float, np.ndarray]],
        event_queue: asyncio.Queue[CandidateEvent] | None = None,
        yield_every: int = 1,
    ) -> dict[str, Any]:
        """Consume a frame iterator asynchronously and emit CandidateEvents."""
        frames_processed = 0
        events_emitted = 0

        for frame_idx, timestamp, frame in frames_iter:
            _, events = self.process_frame(frame, frame_idx=frame_idx, timestamp=timestamp)
            frames_processed += 1
            for evt in events:
                events_emitted += 1
                if event_queue is not None:
                    await event_queue.put(evt)
            if yield_every > 0 and (frames_processed % yield_every == 0):
                await asyncio.sleep(0)

        return {
            "frames_processed": frames_processed,
            "events_emitted": events_emitted,
            "buffer_stats": self.ring_buffer.stats(),
        }


class SyntheticSceneSource:
    """Generates synthetic 1280x720 frames and paired detections for offline testing."""

    def __init__(self, fps: float = 10.0, duration_sec: float = 16.0) -> None:
        self.fps = fps
        self.duration_sec = duration_sec
        self.width = 1280
        self.height = 720
        self.total_frames = int(round(fps * duration_sec))

    def _detections_for_frame(self, frame_idx: int) -> list[Detection]:
        t = frame_idx / self.fps
        dets: list[Detection] = []

        # Event 1 (t=1.0s to t=7.0s): Person enters restricted zone_a_vault (x: 800..1220).
        if 1.0 <= t <= 7.0:
            dets.append(
                Detection(
                    bbox=BBox(x1=920, y1=260, x2=990, y2=440),
                    confidence=0.92,
                    class_id=0,
                    class_name="person",
                )
            )

        # Event 2 (t=2.0s to t=15.0s): Backpack stationary in zone_b_lobby; owner leaves at t=4.0s.
        if 2.0 <= t <= 15.0:
            dets.append(
                Detection(
                    bbox=BBox(x1=300, y1=420, x2=350, y2=475),
                    confidence=0.88,
                    class_id=24,
                    class_name="backpack",
                )
            )
        if 2.0 <= t < 4.0:
            dets.append(
                Detection(
                    bbox=BBox(x1=240, y1=320, x2=310, y2=490),
                    confidence=0.93,
                    class_id=0,
                    class_name="person",
                )
            )

        # Event 3 (t=8.0s to t=13.0s): Person upright in lobby then falls horizontal at t=9.0s.
        if 8.0 <= t < 9.0:
            dets.append(
                Detection(
                    bbox=BBox(x1=500, y1=280, x2=560, y2=460),
                    confidence=0.91,
                    class_id=0,
                    class_name="person",
                )
            )
        elif 9.0 <= t <= 13.0:
            dets.append(
                Detection(
                    bbox=BBox(x1=470, y1=350, x2=630, y2=440),
                    confidence=0.90,
                    class_id=0,
                    class_name="person",
                )
            )

        return dets

    def make_detector(self) -> MockDetector:
        """Return a MockDetector synchronized with this synthetic scene."""
        return MockDetector(
            callback=lambda _frame, frame_idx: self._detections_for_frame(frame_idx)
        )

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        base_ts = 1_700_000_000.0
        for idx in range(self.total_frames):
            ts = base_ts + (idx / self.fps)
            frame = np.full((self.height, self.width, 3), 24, dtype=np.uint8)
            for det in self._detections_for_frame(idx):
                color = (0, 180, 255) if det.class_name == "backpack" else (80, 220, 100)
                cv2.rectangle(
                    frame,
                    (int(det.bbox.x1), int(det.bbox.y1)),
                    (int(det.bbox.x2), int(det.bbox.y2)),
                    color,
                    -1,
                )
            cv2.putText(
                frame,
                f"frame={idx}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (220, 220, 220),
                2,
            )
            yield idx, ts, frame
