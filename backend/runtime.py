"""Shared StreamWatch runtime wiring Tiers 1, 2, and 3 for the FastAPI backend."""

from __future__ import annotations

import asyncio
import base64
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agent.investigator_graph import InvestigatorAgent
from agent.schemas import (
    FrameTrackState,
    InvestigatedIncident,
    Verdict,
)
from agent.tools import InvestigatorToolbox
from agent.vlm_client import create_vlm_client
from edge.detector import BaseDetector, ONNXDetector
from edge.pipeline import EdgePipeline, SyntheticSceneSource
from edge.ring_buffer import VideoRingBuffer
from edge.tracker import ByteTracker
from edge.triggers import TriggerEngine
from memory.ask_agent import EpisodicMemoryService
from memory.clip_store import ClipStore
from memory.metadata_db import IncidentMetadataDB
from memory.vector_index import EpisodicVectorIndex


class StreamWatchRuntime:
    """Thread-safe application runtime managing live stream, Tier 2 agent, and Tier 3 memory."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        zones_path: str | Path = "configs/zones.yaml",
        policies_path: str | Path = "configs/site_policies.json",
        vlm_provider: str | None = None,
        autostart: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.zones_path = Path(zones_path)
        self.policies_path = Path(policies_path)
        self.autostart = autostart

        self._lock = threading.RLock()
        self.ring_buffer = VideoRingBuffer(
            max_duration_sec=60.0, buffer_fps=10.0, store_all_frames=True
        )
        self.tracker = ByteTracker()
        self.trigger_engine = TriggerEngine.from_yaml(self.zones_path)
        self.scene = SyntheticSceneSource(fps=10.0, duration_sec=16.0)
        self.detector = self._init_detector()
        self.pipeline = EdgePipeline(
            detector=self.detector,
            tracker=self.tracker,
            ring_buffer=self.ring_buffer,
            trigger_engine=self.trigger_engine,
        )

        self.clip_store = ClipStore(base_dir=self.data_dir)
        self.toolbox = InvestigatorToolbox(
            ring_buffer=self.ring_buffer,
            clip_store=self.clip_store,
            policies_path=self.policies_path,
        )
        self.vlm_client = create_vlm_client(provider=vlm_provider)
        self.agent = InvestigatorAgent(
            toolbox=self.toolbox,
            vlm_client=self.vlm_client,
            max_steps=4,
        )

        self.metadata_db = IncidentMetadataDB(self.data_dir / "streamwatch.db")
        self.vector_index = EpisodicVectorIndex(qdrant_path=self.data_dir / "qdrant")
        self.memory_service = EpisodicMemoryService(
            metadata_db=self.metadata_db,
            vector_index=self.vector_index,
            vlm_client=self.vlm_client,
        )

        # Live stream & telemetry state
        self.source_mode: str = "synthetic"
        self.file_path: str | None = None
        self.frames_processed: int = 0
        self.current_fps: float = 10.0
        self.active_tracks: int = 0
        self.events_triggered: int = 0
        self.incidents_investigated: int = 0
        self.vlm_calls_made: int = 0
        self.stream_elapsed_sec: float = 0.0
        self.latest_frame_idx: int = 0
        self.latest_timestamp: float = 1_700_000_000.0
        self.latest_jpeg_b64: str = ""
        self.latest_tracks: list[dict[str, Any]] = []

        self._bg_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._frame_cursor: int = 0

    def _init_detector(self) -> BaseDetector:
        model_path = os.getenv("ONNX_MODEL_PATH", "")
        if model_path and Path(model_path).exists():
            try:
                return ONNXDetector(model_path=model_path)
            except Exception:
                pass
        return self.scene.make_detector()

    def _annotate_and_encode(
        self, frame: np.ndarray, state: FrameTrackState
    ) -> str:
        canvas = frame.copy()
        for zone_id, zone in self.trigger_engine.zones.items():
            poly = self.trigger_engine._scaled_polygon(zone, state.width, state.height)
            color = (68, 68, 239) if zone.restricted else (129, 185, 16)
            cv2.polylines(canvas, [poly], isClosed=True, color=color, thickness=2)
            anchor = tuple(poly[0].tolist())
            cv2.putText(
                canvas,
                zone_id,
                (anchor[0] + 6, anchor[1] + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        for tr in state.tracks:
            x1, y1 = int(tr.bbox.x1), int(tr.bbox.y1)
            x2, y2 = int(tr.bbox.x2), int(tr.bbox.y2)
            box_color = (50, 205, 50) if tr.class_name == "person" else (0, 180, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            label = f"#{tr.track_id} {tr.class_name}"
            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

        ok, encoded = cv2.imencode(
            ".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        )
        if not ok:
            return ""
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    def process_single_frame(
        self, frame: np.ndarray, frame_idx: int, timestamp: float
    ) -> list[InvestigatedIncident]:
        """Process one frame through Tier 1 and investigate any triggered events."""
        t0 = time.perf_counter()
        with self._lock:
            state, events = self.pipeline.process_frame(
                frame=frame, frame_idx=frame_idx, timestamp=timestamp
            )
            jpeg_b64 = self._annotate_and_encode(frame, state)
            self.frames_processed += 1
            self.active_tracks = len(state.tracks)
            self.latest_frame_idx = frame_idx
            self.latest_timestamp = timestamp
            self.latest_jpeg_b64 = jpeg_b64
            self.latest_tracks = [tr.model_dump() for tr in state.tracks]
            self.stream_elapsed_sec += 1.0 / self.scene.fps
            elapsed = max(time.perf_counter() - t0, 1e-4)
            self.current_fps = round(min(60.0, 1.0 / elapsed), 1)
            self.events_triggered += len(events)

        created: list[InvestigatedIncident] = []
        for evt in events:
            incident = self.agent.investigate(evt, export_clip=True)
            self.memory_service.index_incident(incident)
            with self._lock:
                self.incidents_investigated += 1
                # Count VLM triage + decision turns (1 + number of tool rounds + 1)
                self.vlm_calls_made += max(1, len(incident.tool_steps) + 1)
            created.append(incident)
        return created

    def ensure_initial_frame(self) -> None:
        """Render an initial annotated frame if no frames have been processed yet."""
        with self._lock:
            if self.latest_jpeg_b64:
                return
        frame_idx, ts, frame = next(iter(self.scene))
        self.process_single_frame(frame, frame_idx=frame_idx, timestamp=ts)

    def step_synthetic_burst(
        self, num_frames: int = 160, fps: float = 10.0
    ) -> list[InvestigatedIncident]:
        """Run a deterministic synthetic burst through Tier 1 -> Tier 2 -> Tier 3."""
        scene = SyntheticSceneSource(fps=fps, duration_sec=num_frames / fps)
        all_incidents: list[InvestigatedIncident] = []
        base_offset = self.frames_processed
        for idx, ts, frame in scene:
            adjusted_ts = ts + (base_offset / fps)
            created = self.process_single_frame(
                frame=frame, frame_idx=base_offset + idx, timestamp=adjusted_ts
            )
            all_incidents.extend(created)
        return all_incidents

    def set_source(self, mode: str, file_path: str | None = None) -> dict[str, Any]:
        """Switch stream source mode or reset synthetic cursor."""
        with self._lock:
            if mode == "reset":
                self._frame_cursor = 0
                self.source_mode = "synthetic"
                self.file_path = None
            elif mode in {"synthetic", "paused", "file"}:
                self.source_mode = mode
                self.file_path = file_path
            else:
                raise ValueError(f"Unsupported stream mode: {mode}")
            return {
                "source_mode": self.source_mode,
                "file_path": self.file_path,
            }

    def get_zones_payload(self) -> list[dict[str, Any]]:
        """Return configured ROI zones for UI overlay display."""
        return [
            {
                "zone_id": z.zone_id,
                "polygon": z.polygon,
                "restricted": z.restricted,
                "loiter_dwell_sec": z.loiter_dwell_sec,
            }
            for z in self.trigger_engine.zones.values()
        ]

    def get_telemetry(self) -> dict[str, Any]:
        """Return current runtime telemetry and VLM savings metrics."""
        with self._lock:
            naive_calls = max(1, int(round(self.stream_elapsed_sec)))
            savings = (
                round(
                    max(0.0, (1.0 - (self.vlm_calls_made / naive_calls)) * 100.0),
                    2,
                )
                if self.frames_processed > 0
                else 0.0
            )
            incidents = self.metadata_db.list_incidents(limit=500)
            verdict_counts = {v.value: 0 for v in Verdict}
            for inc in incidents:
                verdict_counts[inc.report.verdict.value] += 1

            return {
                "source_mode": self.source_mode,
                "frames_processed": self.frames_processed,
                "fps": self.current_fps,
                "active_tracks": self.active_tracks,
                "events_triggered": self.events_triggered,
                "incidents_investigated": len(incidents),
                "vlm_calls_made": self.vlm_calls_made,
                "naive_1fps_baseline_calls": naive_calls,
                "vlm_savings_pct": savings,
                "verdict_counts": verdict_counts,
                "vlm_provider": self.vlm_client.provider_name,
            }

    def get_stream_packet(self) -> dict[str, Any]:
        """Return latest WebSocket telemetry_frame payload."""
        self.ensure_initial_frame()
        with self._lock:
            return {
                "type": "telemetry_frame",
                "frame_idx": self.latest_frame_idx,
                "timestamp": self.latest_timestamp,
                "jpeg_base64": self.latest_jpeg_b64,
                "tracks": self.latest_tracks,
                "zones": self.get_zones_payload(),
                "telemetry": self.get_telemetry(),
            }

    async def _background_loop(self) -> None:
        frames = list(self.scene)
        while not self._stop_event.is_set():
            if self.source_mode == "paused" or not frames:
                await asyncio.sleep(0.15)
                continue

            idx_in_loop = self._frame_cursor % len(frames)
            _, _, frame = frames[idx_in_loop]
            global_idx = self._frame_cursor
            ts = 1_700_000_000.0 + (global_idx / self.scene.fps)
            self._frame_cursor += 1
            await asyncio.to_thread(self.process_single_frame, frame, global_idx, ts)
            await asyncio.sleep(1.0 / self.scene.fps)

    def start_background_loop(self) -> None:
        if not self.autostart:
            return
        if self._bg_task is None or self._bg_task.done():
            self._stop_event.clear()
            self._bg_task = asyncio.create_task(self._background_loop())

    async def stop_background_loop(self) -> None:
        self._stop_event.set()
        if self._bg_task is not None:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass
            self._bg_task = None

    def close(self) -> None:
        """Close SQLite and Qdrant resources cleanly."""
        self.memory_service.close()
