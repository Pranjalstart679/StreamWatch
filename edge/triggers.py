"""Deterministic spatio-temporal trigger engine with cooldown deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import yaml

from agent.schemas import (
    BBox,
    CandidateEvent,
    FrameTrackState,
    TrackedObject,
    TriggerType,
)


@dataclass
class ZoneConfig:
    """Configured polygon ROI zone and intrusion thresholds."""

    zone_id: str
    polygon: list[tuple[float, float]]
    restricted: bool
    allowed_classes: set[str]
    loiter_dwell_sec: float


@dataclass
class _TrackZoneMemory:
    entered_ts: float
    last_seen_ts: float


@dataclass
class _UnattendedMemory:
    anchor_centroid: tuple[float, float]
    stationary_since_ts: float
    unattended_since_ts: float | None = None


@dataclass
class _FallSample:
    timestamp: float
    aspect_ratio: float
    speed_px_s: float


class TriggerEngine:
    """Evaluates spatio-temporal anomaly rules on FrameTrackState streams."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        ref = config.get("frame_reference_size", [1280, 720])
        self.ref_width = float(ref[0])
        self.ref_height = float(ref[1])
        self.cooldown_seconds = float(config.get("cooldown_seconds", 30.0))

        self.zones: dict[str, ZoneConfig] = {}
        for zone_id, zcfg in config.get("zones", {}).items():
            poly = [(float(pt[0]), float(pt[1])) for pt in zcfg["polygon"]]
            self.zones[zone_id] = ZoneConfig(
                zone_id=zone_id,
                polygon=poly,
                restricted=bool(zcfg.get("restricted", False)),
                allowed_classes=set(zcfg.get("allowed_classes", [])),
                loiter_dwell_sec=float(zcfg.get("loiter_dwell_sec", 5.0)),
            )

        trig_cfg = config.get("triggers", {})
        self.unattended_cfg = trig_cfg.get("unattended_object", {})
        self.fall_cfg = trig_cfg.get("fall_anomaly", {})
        self.near_miss_cfg = trig_cfg.get("near_miss_proximity", {})

        self._zone_dwell: dict[tuple[str, int], _TrackZoneMemory] = {}
        self._unattended: dict[int, _UnattendedMemory] = {}
        self._fall_history: dict[int, list[_FallSample]] = {}
        self._fall_candidate_since: dict[int, float] = {}
        self._cooldowns: dict[tuple[str, int, str], float] = {}

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/zones.yaml") -> TriggerEngine:
        """Load trigger and zone configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        return cls(config=config)

    def _is_on_cooldown(
        self, trigger_type: TriggerType, track_id: int, zone_id: str | None, ts: float
    ) -> bool:
        key = (trigger_type.value, track_id, zone_id or "")
        last_ts = self._cooldowns.get(key)
        if last_ts is not None and (ts - last_ts) < self.cooldown_seconds:
            return True
        return False

    def _mark_triggered(
        self, trigger_type: TriggerType, track_id: int, zone_id: str | None, ts: float
    ) -> None:
        key = (trigger_type.value, track_id, zone_id or "")
        self._cooldowns[key] = ts

    def _scaled_polygon(
        self, zone: ZoneConfig, width: int, height: int
    ) -> np.ndarray:
        sx = width / max(self.ref_width, 1.0)
        sy = height / max(self.ref_height, 1.0)
        pts = [[int(round(x * sx)), int(round(y * sy))] for x, y in zone.polygon]
        return np.array(pts, dtype=np.int32)

    @staticmethod
    def _point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
        return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0

    @staticmethod
    def _format_iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()

    @staticmethod
    def _make_event_id(trigger_type: TriggerType, frame_idx: int, track_id: int) -> str:
        return f"evt_{trigger_type.value}_{frame_idx}_{track_id}_{uuid4().hex[:6]}"

    def _check_zone_intrusion(
        self, frame_state: FrameTrackState
    ) -> list[CandidateEvent]:
        events: list[CandidateEvent] = []
        ts = frame_state.timestamp
        active_pairs: set[tuple[str, int]] = set()

        for zone_id, zone in self.zones.items():
            poly = self._scaled_polygon(zone, frame_state.width, frame_state.height)
            for track in frame_state.tracks:
                if track.class_name in zone.allowed_classes and not zone.restricted:
                    continue
                if not zone.restricted and track.class_name in zone.allowed_classes:
                    continue

                if self._point_in_polygon(track.bbox.centroid, poly):
                    pair = (zone_id, track.track_id)
                    active_pairs.add(pair)
                    mem = self._zone_dwell.get(pair)
                    if mem is None:
                        mem = _TrackZoneMemory(entered_ts=ts, last_seen_ts=ts)
                        self._zone_dwell[pair] = mem
                    else:
                        mem.last_seen_ts = ts

                    dwell_sec = ts - mem.entered_ts
                    if dwell_sec >= zone.loiter_dwell_sec and (
                        zone.restricted or track.class_name not in zone.allowed_classes
                    ):
                        if not self._is_on_cooldown(
                            TriggerType.ZONE_INTRUSION, track.track_id, zone_id, ts
                        ):
                            self._mark_triggered(
                                TriggerType.ZONE_INTRUSION, track.track_id, zone_id, ts
                            )
                            events.append(
                                CandidateEvent(
                                    event_id=self._make_event_id(
                                        TriggerType.ZONE_INTRUSION,
                                        frame_state.frame_idx,
                                        track.track_id,
                                    ),
                                    trigger_type=TriggerType.ZONE_INTRUSION,
                                    timestamp=ts,
                                    timestamp_iso=self._format_iso(ts),
                                    frame_idx=frame_state.frame_idx,
                                    zone_id=zone_id,
                                    primary_track_id=track.track_id,
                                    detected_classes=[track.class_name],
                                    trigger_reason=(
                                        f"{track.class_name} (track {track.track_id}) dwelled in "
                                        f"{zone_id} for {dwell_sec:.2f}s (threshold {zone.loiter_dwell_sec:.2f}s)"
                                    ),
                                    trigger_metrics={
                                        "dwell_sec": round(dwell_sec, 3),
                                        "threshold_sec": zone.loiter_dwell_sec,
                                        "speed_px_s": round(track.speed_px_s, 2),
                                    },
                                    snapshot_bbox=track.bbox,
                                )
                            )

        stale_pairs = [
            pair
            for pair, mem in self._zone_dwell.items()
            if pair not in active_pairs and (ts - mem.last_seen_ts) > 2.0
        ]
        for pair in stale_pairs:
            del self._zone_dwell[pair]

        return events

    def _find_containing_zone(
        self, bbox: BBox, width: int, height: int
    ) -> str | None:
        for zone_id, zone in self.zones.items():
            poly = self._scaled_polygon(zone, width, height)
            if self._point_in_polygon(bbox.centroid, poly):
                return zone_id
        return None

    def _check_unattended_objects(
        self, frame_state: FrameTrackState
    ) -> list[CandidateEvent]:
        events: list[CandidateEvent] = []
        target_classes = set(
            self.unattended_cfg.get("target_classes", ["backpack", "suitcase", "handbag"])
        )
        owner_classes = set(self.unattended_cfg.get("owner_classes", ["person"]))
        stationary_dwell_sec = float(
            self.unattended_cfg.get("stationary_dwell_sec", 5.0)
        )
        max_motion_px = float(self.unattended_cfg.get("max_motion_px", 15.0))
        owner_radius_px = float(self.unattended_cfg.get("owner_radius_px", 180.0))

        ts = frame_state.timestamp
        owners = [t for t in frame_state.tracks if t.class_name in owner_classes]
        seen_ids: set[int] = set()

        for track in frame_state.tracks:
            if track.class_name not in target_classes:
                continue
            seen_ids.add(track.track_id)
            cx, cy = track.bbox.centroid

            mem = self._unattended.get(track.track_id)
            if mem is None:
                mem = _UnattendedMemory(
                    anchor_centroid=(cx, cy), stationary_since_ts=ts
                )
                self._unattended[track.track_id] = mem
            else:
                dist_moved = float(
                    np.hypot(cx - mem.anchor_centroid[0], cy - mem.anchor_centroid[1])
                )
                if dist_moved > max_motion_px:
                    mem.anchor_centroid = (cx, cy)
                    mem.stationary_since_ts = ts
                    mem.unattended_since_ts = None

            min_owner_dist = float("inf")
            for owner in owners:
                ox, oy = owner.bbox.centroid
                d = float(np.hypot(cx - ox, cy - oy))
                if d < min_owner_dist:
                    min_owner_dist = d

            has_nearby_owner = min_owner_dist <= owner_radius_px
            if has_nearby_owner:
                mem.unattended_since_ts = None
                continue

            if mem.unattended_since_ts is None:
                mem.unattended_since_ts = ts

            unattended_sec = ts - mem.unattended_since_ts
            stationary_sec = ts - mem.stationary_since_ts
            if unattended_sec >= stationary_dwell_sec and stationary_sec >= stationary_dwell_sec:
                zone_id = self._find_containing_zone(
                    track.bbox, frame_state.width, frame_state.height
                )
                if not self._is_on_cooldown(
                    TriggerType.UNATTENDED_OBJECT, track.track_id, zone_id, ts
                ):
                    self._mark_triggered(
                        TriggerType.UNATTENDED_OBJECT, track.track_id, zone_id, ts
                    )
                    events.append(
                        CandidateEvent(
                            event_id=self._make_event_id(
                                TriggerType.UNATTENDED_OBJECT,
                                frame_state.frame_idx,
                                track.track_id,
                            ),
                            trigger_type=TriggerType.UNATTENDED_OBJECT,
                            timestamp=ts,
                            timestamp_iso=self._format_iso(ts),
                            frame_idx=frame_state.frame_idx,
                            zone_id=zone_id,
                            primary_track_id=track.track_id,
                            detected_classes=[track.class_name],
                            trigger_reason=(
                                f"Stationary {track.class_name} (track {track.track_id}) unattended "
                                f"for {unattended_sec:.2f}s (nearest person "
                                f"{'none' if min_owner_dist == float('inf') else f'{min_owner_dist:.1f}px'})"
                            ),
                            trigger_metrics={
                                "unattended_sec": round(unattended_sec, 3),
                                "stationary_sec": round(stationary_sec, 3),
                                "nearest_owner_px": (
                                    None
                                    if min_owner_dist == float("inf")
                                    else round(min_owner_dist, 1)
                                ),
                            },
                            snapshot_bbox=track.bbox,
                        )
                    )

        for tid in [k for k in self._unattended if k not in seen_ids]:
            del self._unattended[tid]

        return events

    def _check_fall_anomaly(
        self, frame_state: FrameTrackState
    ) -> list[CandidateEvent]:
        events: list[CandidateEvent] = []
        target_classes = set(self.fall_cfg.get("target_classes", ["person"]))
        prev_max_ar = float(self.fall_cfg.get("previous_max_aspect_ratio", 0.85))
        min_post_ar = float(
            self.fall_cfg.get("min_aspect_ratio_width_over_height", 1.25)
        )
        transition_window_sec = float(self.fall_cfg.get("transition_window_sec", 1.5))
        post_fall_max_speed = float(
            self.fall_cfg.get("post_fall_max_speed_px_s", 25.0)
        )
        post_fall_confirm_sec = float(self.fall_cfg.get("post_fall_confirm_sec", 1.0))

        ts = frame_state.timestamp
        seen_ids: set[int] = set()

        for track in frame_state.tracks:
            if track.class_name not in target_classes:
                continue
            seen_ids.add(track.track_id)
            ar = track.bbox.aspect_ratio

            hist = self._fall_history.setdefault(track.track_id, [])
            hist.append(
                _FallSample(timestamp=ts, aspect_ratio=ar, speed_px_s=track.speed_px_s)
            )
            cutoff = ts - (transition_window_sec + post_fall_confirm_sec + 1.0)
            while hist and hist[0].timestamp < cutoff:
                hist.pop(0)

            had_upright = any(
                s.aspect_ratio <= prev_max_ar and (ts - s.timestamp) >= 0.2
                for s in hist
            )
            is_horizontal_and_still = (
                ar >= min_post_ar and track.speed_px_s <= post_fall_max_speed
            )

            if had_upright and is_horizontal_and_still:
                if track.track_id not in self._fall_candidate_since:
                    self._fall_candidate_since[track.track_id] = ts
                immobile_sec = ts - self._fall_candidate_since[track.track_id]
                if immobile_sec >= post_fall_confirm_sec:
                    zone_id = self._find_containing_zone(
                        track.bbox, frame_state.width, frame_state.height
                    )
                    if not self._is_on_cooldown(
                        TriggerType.FALL_ANOMALY, track.track_id, zone_id, ts
                    ):
                        self._mark_triggered(
                            TriggerType.FALL_ANOMALY, track.track_id, zone_id, ts
                        )
                        events.append(
                            CandidateEvent(
                                event_id=self._make_event_id(
                                    TriggerType.FALL_ANOMALY,
                                    frame_state.frame_idx,
                                    track.track_id,
                                ),
                                trigger_type=TriggerType.FALL_ANOMALY,
                                timestamp=ts,
                                timestamp_iso=self._format_iso(ts),
                                frame_idx=frame_state.frame_idx,
                                zone_id=zone_id,
                                primary_track_id=track.track_id,
                                detected_classes=[track.class_name],
                                trigger_reason=(
                                    f"Posture collapse detected for {track.class_name} "
                                    f"(track {track.track_id}): aspect_ratio={ar:.2f}, "
                                    f"immobile={immobile_sec:.2f}s"
                                ),
                                trigger_metrics={
                                    "aspect_ratio": round(ar, 3),
                                    "immobile_sec": round(immobile_sec, 3),
                                    "speed_px_s": round(track.speed_px_s, 2),
                                },
                                snapshot_bbox=track.bbox,
                            )
                        )
            else:
                self._fall_candidate_since.pop(track.track_id, None)

        return events

    def _check_near_miss_proximity(
        self, frame_state: FrameTrackState
    ) -> list[CandidateEvent]:
        events: list[CandidateEvent] = []
        raw_pairs = self.near_miss_cfg.get(
            "class_pairs", [["person", "car"], ["person", "truck"], ["car", "car"]]
        )
        allowed_pairs = {frozenset((p[0], p[1])) for p in raw_pairs}
        max_ttc = float(self.near_miss_cfg.get("max_ttc_sec", 1.8))
        min_closing_speed = float(
            self.near_miss_cfg.get("min_closing_speed_px_s", 60.0)
        )
        dist_thresh = float(self.near_miss_cfg.get("distance_threshold_px", 220.0))

        ts = frame_state.timestamp
        tracks = frame_state.tracks

        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                t1, t2 = tracks[i], tracks[j]
                pair_key = frozenset((t1.class_name, t2.class_name))
                if pair_key not in allowed_pairs:
                    continue

                p1 = np.array(t1.bbox.centroid, dtype=np.float64)
                p2 = np.array(t2.bbox.centroid, dtype=np.float64)
                rel_pos = p2 - p1
                dist = float(np.linalg.norm(rel_pos))
                if dist < 1e-3 or dist > dist_thresh:
                    continue

                v1 = np.array(t1.velocity_px_s, dtype=np.float64)
                v2 = np.array(t2.velocity_px_s, dtype=np.float64)
                rel_vel = v2 - v1
                # Positive closing speed means distance is shrinking.
                closing_speed = float(-np.dot(rel_pos, rel_vel) / dist)
                if closing_speed < min_closing_speed:
                    continue

                ttc = dist / closing_speed
                if ttc <= max_ttc:
                    primary, secondary = (
                        (t1, t2) if t1.track_id < t2.track_id else (t2, t1)
                    )
                    zone_id = self._find_containing_zone(
                        primary.bbox, frame_state.width, frame_state.height
                    )
                    if not self._is_on_cooldown(
                        TriggerType.NEAR_MISS_PROXIMITY, primary.track_id, zone_id, ts
                    ):
                        self._mark_triggered(
                            TriggerType.NEAR_MISS_PROXIMITY, primary.track_id, zone_id, ts
                        )
                        events.append(
                            CandidateEvent(
                                event_id=self._make_event_id(
                                    TriggerType.NEAR_MISS_PROXIMITY,
                                    frame_state.frame_idx,
                                    primary.track_id,
                                ),
                                trigger_type=TriggerType.NEAR_MISS_PROXIMITY,
                                timestamp=ts,
                                timestamp_iso=self._format_iso(ts),
                                frame_idx=frame_state.frame_idx,
                                zone_id=zone_id,
                                primary_track_id=primary.track_id,
                                secondary_track_id=secondary.track_id,
                                detected_classes=[primary.class_name, secondary.class_name],
                                trigger_reason=(
                                    f"Near-miss between {primary.class_name} (track {primary.track_id}) "
                                    f"and {secondary.class_name} (track {secondary.track_id}): "
                                    f"TTC={ttc:.2f}s at {dist:.1f}px"
                                ),
                                trigger_metrics={
                                    "ttc_sec": round(ttc, 3),
                                    "distance_px": round(dist, 1),
                                    "closing_speed_px_s": round(closing_speed, 1),
                                },
                                snapshot_bbox=primary.bbox,
                            )
                        )
        return events

    def evaluate(self, frame_state: FrameTrackState) -> list[CandidateEvent]:
        """Evaluate all enabled triggers for the current frame state."""
        events: list[CandidateEvent] = []
        events.extend(self._check_zone_intrusion(frame_state))
        events.extend(self._check_unattended_objects(frame_state))
        events.extend(self._check_fall_anomaly(frame_state))
        events.extend(self._check_near_miss_proximity(frame_state))
        return events
