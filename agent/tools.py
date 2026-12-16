"""Five concrete investigation tools operating on VideoRingBuffer, ClipStore, and site policies."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from agent.schemas import CandidateEvent, EvidenceArtifact, ToolStep
from agent.vlm_client import _classify_hsv_color
from edge.ring_buffer import BufferedFrame, VideoRingBuffer
from memory.clip_store import ClipStore

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class InvestigatorToolbox:
    """Executes the 5 Tier 2 investigator tools and logs auditable ToolSteps."""

    def __init__(
        self,
        ring_buffer: VideoRingBuffer,
        clip_store: ClipStore,
        policies_path: str | Path = "configs/site_policies.json",
    ) -> None:
        self.ring_buffer = ring_buffer
        self.clip_store = clip_store
        self.policies_path = Path(policies_path)
        self._events: dict[str, CandidateEvent] = {}
        self._policies: dict[str, Any] = {}
        if self.policies_path.exists():
            with open(self.policies_path, "r", encoding="utf-8") as f:
                self._policies = json.load(f)

    def register_event(self, event: CandidateEvent) -> None:
        """Register a CandidateEvent so tools can resolve event_id -> timestamp/bbox."""
        self._events[event.event_id] = event

    def _require_event(self, event_id: str) -> CandidateEvent:
        if event_id not in self._events:
            raise KeyError(f"Unknown event_id: {event_id}")
        return self._events[event_id]

    @staticmethod
    def _evenly_sample(items: list[BufferedFrame], n: int) -> list[BufferedFrame]:
        if len(items) <= n:
            return items
        indices = np.linspace(0, len(items) - 1, num=max(1, n), dtype=int)
        seen: set[int] = set()
        sampled: list[BufferedFrame] = []
        for idx in indices.tolist():
            if idx not in seen:
                seen.add(idx)
                sampled.append(items[idx])
        return sampled

    def sample_key_frames(
        self, event_id: str, window_sec: float = 6.0, n_frames: int = 4
    ) -> tuple[dict[str, Any], list[EvidenceArtifact]]:
        """Sample keyframes centered on the trigger timestamp and save annotated JPEGs."""
        event = self._require_event(event_id)
        half = window_sec / 2.0
        window = self.ring_buffer.get_window(event.timestamp - half, event.timestamp + half)
        if not window:
            nearest = self.ring_buffer.get_nearest_frame(event.timestamp)
            window = [nearest] if nearest is not None else []

        sampled = self._evenly_sample(window, max(1, n_frames))
        artifacts: list[EvidenceArtifact] = []
        frames_meta: list[dict[str, Any]] = []

        for idx, bf in enumerate(sampled):
            annotated = bf.frame.copy()
            target_track = next(
                (t for t in bf.track_state.tracks if t.track_id == event.primary_track_id),
                None,
            )
            bbox = target_track.bbox if target_track is not None else event.snapshot_bbox
            cv2.rectangle(
                annotated,
                (int(bbox.x1), int(bbox.y1)),
                (int(bbox.x2), int(bbox.y2)),
                (0, 215, 255),
                2,
            )
            path = self.clip_store.save_jpeg(
                event_id, f"keyframe_{idx}_f{bf.frame_idx}", annotated
            )
            artifacts.append(
                EvidenceArtifact(
                    artifact_id=f"art_{uuid4().hex[:8]}",
                    event_id=event_id,
                    kind="keyframe",
                    file_path=str(path),
                    frame_idx=bf.frame_idx,
                    timestamp=bf.timestamp,
                    description=f"Sampled keyframe at t={bf.timestamp:.2f}",
                )
            )
            frames_meta.append(
                {
                    "frame_idx": bf.frame_idx,
                    "timestamp": round(bf.timestamp, 3),
                    "tracks": [
                        {
                            "track_id": t.track_id,
                            "class_name": t.class_name,
                            "speed_px_s": round(t.speed_px_s, 1),
                        }
                        for t in bf.track_state.tracks
                    ],
                    "path": str(path),
                }
            )

        return {
            "event_id": event_id,
            "sampled_count": len(frames_meta),
            "frames": frames_meta,
        }, artifacts

    def zoom_crop_track(
        self,
        event_id: str,
        track_id: int,
        frame_idx: int | None = None,
        padding: float = 0.25,
    ) -> tuple[dict[str, Any], list[EvidenceArtifact]]:
        """Crop tightly around the target track bbox at full source resolution."""
        event = self._require_event(event_id)
        bf = (
            self.ring_buffer.get_frame_by_index(frame_idx)
            if frame_idx is not None
            else self.ring_buffer.get_nearest_frame(event.timestamp)
        )
        if bf is None:
            return {
                "event_id": event_id,
                "track_id": track_id,
                "found": False,
                "error": "No buffered frame available",
            }, []

        target = next((t for t in bf.track_state.tracks if t.track_id == track_id), None)
        bbox = target.bbox if target is not None else event.snapshot_bbox
        h, w = bf.frame.shape[:2]
        pad_x = bbox.width * max(0.0, padding)
        pad_y = bbox.height * max(0.0, padding)
        x1 = max(0, int(round(bbox.x1 - pad_x)))
        y1 = max(0, int(round(bbox.y1 - pad_y)))
        x2 = min(w, int(round(bbox.x2 + pad_x)))
        y2 = min(h, int(round(bbox.y2 + pad_y)))

        crop = bf.frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = bf.frame

        color_label = _classify_hsv_color(crop)
        path = self.clip_store.save_jpeg(
            event_id, f"zoom_t{track_id}_f{bf.frame_idx}", crop
        )
        artifact = EvidenceArtifact(
            artifact_id=f"art_{uuid4().hex[:8]}",
            event_id=event_id,
            kind="zoom_crop",
            file_path=str(path),
            frame_idx=bf.frame_idx,
            timestamp=bf.timestamp,
            description=f"Zoom crop for track {track_id} (dominant_color={color_label})",
        )
        return {
            "event_id": event_id,
            "track_id": track_id,
            "found": True,
            "frame_idx": bf.frame_idx,
            "crop_width": int(crop.shape[1]),
            "crop_height": int(crop.shape[0]),
            "dominant_color": color_label,
            "path": str(path),
        }, [artifact]

    def rewind_context(
        self, event_id: str, seconds_before: float = 12.0, n_frames: int = 4
    ) -> tuple[dict[str, Any], list[EvidenceArtifact]]:
        """Retrieve pre-trigger frames from RingBuffer to determine causality."""
        event = self._require_event(event_id)
        window = self.ring_buffer.get_window(
            event.timestamp - seconds_before, event.timestamp
        )
        sampled = self._evenly_sample(window, max(1, n_frames))
        artifacts: list[EvidenceArtifact] = []
        observed_classes: set[str] = set()
        person_present_earlier = False

        for idx, bf in enumerate(sampled):
            for tr in bf.track_state.tracks:
                observed_classes.add(tr.class_name)
                if tr.class_name == "person":
                    person_present_earlier = True
            path = self.clip_store.save_jpeg(
                event_id, f"rewind_{idx}_f{bf.frame_idx}", bf.frame
            )
            artifacts.append(
                EvidenceArtifact(
                    artifact_id=f"art_{uuid4().hex[:8]}",
                    event_id=event_id,
                    kind="rewind_frame",
                    file_path=str(path),
                    frame_idx=bf.frame_idx,
                    timestamp=bf.timestamp,
                    description=f"Pre-trigger context frame at t={bf.timestamp:.2f}",
                )
            )

        return {
            "event_id": event_id,
            "seconds_before": seconds_before,
            "sampled_count": len(sampled),
            "observed_classes": sorted(observed_classes),
            "person_present_earlier": person_present_earlier,
            "paths": [a.file_path for a in artifacts],
        }, artifacts

    def get_track_kinematics(
        self, event_id: str, track_id: int
    ) -> tuple[dict[str, Any], list[EvidenceArtifact]]:
        """Compute numerical dwell time, path length, speed, and aspect ratio stats."""
        self._require_event(event_id)
        history = self.ring_buffer.get_track_history(track_id)
        if not history:
            return {
                "event_id": event_id,
                "track_id": track_id,
                "sample_count": 0,
                "dwell_sec": 0.0,
                "path_length_px": 0.0,
                "displacement_px": 0.0,
                "avg_speed_px_s": 0.0,
                "peak_speed_px_s": 0.0,
                "min_aspect_ratio": 0.0,
                "max_aspect_ratio": 0.0,
                "aspect_ratio_delta": 0.0,
            }, []

        dwell_sec = history[-1][0] - history[0][0]
        centroids = [tr.bbox.centroid for _, _, tr in history]
        path_len = 0.0
        for i in range(1, len(centroids)):
            path_len += float(
                np.hypot(
                    centroids[i][0] - centroids[i - 1][0],
                    centroids[i][1] - centroids[i - 1][1],
                )
            )
        displacement = float(
            np.hypot(
                centroids[-1][0] - centroids[0][0],
                centroids[-1][1] - centroids[0][1],
            )
        )
        speeds = [tr.speed_px_s for _, _, tr in history]
        ars = [tr.bbox.aspect_ratio for _, _, tr in history]

        return {
            "event_id": event_id,
            "track_id": track_id,
            "sample_count": len(history),
            "dwell_sec": round(dwell_sec, 3),
            "path_length_px": round(path_len, 2),
            "displacement_px": round(displacement, 2),
            "avg_speed_px_s": round(float(np.mean(speeds)), 2),
            "peak_speed_px_s": round(float(np.max(speeds)), 2),
            "min_aspect_ratio": round(float(np.min(ars)), 3),
            "max_aspect_ratio": round(float(np.max(ars)), 3),
            "aspect_ratio_delta": round(float(ars[-1] - ars[0]), 3),
        }, []

    def check_site_policy(
        self, zone_id: str | None, timestamp_iso: str
    ) -> tuple[dict[str, Any], list[EvidenceArtifact]]:
        """Check configs/site_policies.json for authorized schedule exceptions."""
        zones = self._policies.get("zones", {})
        if not zone_id or zone_id not in zones:
            return {
                "zone_id": zone_id,
                "policy_found": False,
                "access_level": "unknown",
                "authorized_window_active": False,
                "matching_windows": [],
                "unattended_items_allowed": False,
            }, []

        dt = datetime.fromisoformat(timestamp_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        day_name = _DAY_NAMES[dt_utc.weekday()]
        hour = dt_utc.hour

        zone_policy = zones[zone_id]
        matching: list[str] = []
        for win in zone_policy.get("authorized_windows", []):
            days = win.get("days", [])
            start_h = int(win.get("start_hour", 0))
            end_h = int(win.get("end_hour", 0))
            if day_name in days and start_h <= hour < end_h:
                matching.append(str(win.get("name", "authorized_window")))

        return {
            "zone_id": zone_id,
            "policy_found": True,
            "access_level": zone_policy.get("access_level", "restricted"),
            "authorized_window_active": len(matching) > 0,
            "matching_windows": matching,
            "unattended_items_allowed": bool(
                zone_policy.get("unattended_items_allowed", False)
            ),
            "checked_utc_day": day_name,
            "checked_utc_hour": hour,
        }, []

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        step_index: int,
    ) -> tuple[ToolStep, dict[str, Any], list[EvidenceArtifact]]:
        """Dispatch a tool call by name, time it, and return ToolStep + artifacts."""
        t0 = time.perf_counter()
        dispatch = {
            "sample_key_frames": self.sample_key_frames,
            "zoom_crop_track": self.zoom_crop_track,
            "rewind_context": self.rewind_context,
            "get_track_kinematics": self.get_track_kinematics,
            "check_site_policy": self.check_site_policy,
        }
        if tool_name not in dispatch:
            raise ValueError(f"Unsupported investigator tool: {tool_name}")

        result, artifacts = dispatch[tool_name](**arguments)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        summary_items = [
            f"{k}={v}"
            for k, v in result.items()
            if k not in {"frames", "paths"} and not isinstance(v, list)
        ]
        if "frames" in result:
            summary_items.append(f"frames={len(result['frames'])}")
        if "matching_windows" in result:
            summary_items.append(f"matching_windows={result['matching_windows']}")

        step = ToolStep(
            step_index=step_index,
            tool_name=tool_name,
            arguments=arguments,
            result_summary=", ".join(summary_items),
            artifacts_created=[a.file_path for a in artifacts],
            latency_ms=latency_ms,
        )
        return step, result, artifacts
