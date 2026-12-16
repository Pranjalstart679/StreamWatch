"""Pure-NumPy ByteTrack-style multi-object tracker for Tier 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent.schemas import BBox, Detection, TrackedObject


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter_area + 1e-6
    return inter_area / union


def _greedy_match(
    iou_matrix: np.ndarray, iou_thresh: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match rows to columns greedily by descending IoU above threshold."""
    n_rows, n_cols = iou_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches: list[tuple[int, int]] = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()

    flat_indices = np.argsort(iou_matrix, axis=None)[::-1]
    for flat_idx in flat_indices:
        r = int(flat_idx // n_cols)
        c = int(flat_idx % n_cols)
        if r in used_rows or c in used_cols:
            continue
        if iou_matrix[r, c] < iou_thresh:
            break
        used_rows.add(r)
        used_cols.add(c)
        matches.append((r, c))

    unmatched_rows = [r for r in range(n_rows) if r not in used_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in used_cols]
    return matches, unmatched_rows, unmatched_cols


@dataclass
class _TrackSlot:
    track_id: int
    class_id: int
    class_name: str
    bbox: BBox
    confidence: float
    velocity_px_s: tuple[float, float]
    speed_px_s: float
    age_frames: int
    first_seen_ts: float
    last_seen_ts: float
    lost_frames: int = 0


class ByteTracker:
    """Two-stage IoU association tracker preserving IDs across brief low-conf occlusions."""

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        match_iou_thresh: float = 0.25,
        max_lost_frames: int = 30,
        velocity_ema_alpha: float = 0.4,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_thresh = match_iou_thresh
        self.max_lost_frames = max_lost_frames
        self.velocity_ema_alpha = velocity_ema_alpha
        self._next_track_id = 1
        self._tracks: dict[int, _TrackSlot] = {}

    def _update_slot(self, slot: _TrackSlot, det: Detection, timestamp: float) -> None:
        dt = timestamp - slot.last_seen_ts
        if dt > 1e-4:
            prev_cx, prev_cy = slot.bbox.centroid
            curr_cx, curr_cy = det.bbox.centroid
            inst_vx = (curr_cx - prev_cx) / dt
            inst_vy = (curr_cy - prev_cy) / dt
            a = self.velocity_ema_alpha
            vx = a * inst_vx + (1.0 - a) * slot.velocity_px_s[0]
            vy = a * inst_vy + (1.0 - a) * slot.velocity_px_s[1]
        else:
            vx, vy = slot.velocity_px_s

        slot.bbox = det.bbox
        slot.confidence = det.confidence
        slot.class_id = det.class_id
        slot.class_name = det.class_name
        slot.velocity_px_s = (float(vx), float(vy))
        slot.speed_px_s = float(np.hypot(vx, vy))
        slot.age_frames += 1
        slot.last_seen_ts = timestamp
        slot.lost_frames = 0

    def _create_slot(self, det: Detection, timestamp: float) -> _TrackSlot:
        track_id = self._next_track_id
        self._next_track_id += 1
        slot = _TrackSlot(
            track_id=track_id,
            class_id=det.class_id,
            class_name=det.class_name,
            bbox=det.bbox,
            confidence=det.confidence,
            velocity_px_s=(0.0, 0.0),
            speed_px_s=0.0,
            age_frames=1,
            first_seen_ts=timestamp,
            last_seen_ts=timestamp,
            lost_frames=0,
        )
        self._tracks[track_id] = slot
        return slot

    def update(self, detections: list[Detection], timestamp: float) -> list[TrackedObject]:
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        track_ids = list(self._tracks.keys())
        matched_track_ids: set[int] = set()

        # Stage 1: Associate high-confidence detections with existing tracks (same class).
        unmatched_high_indices = list(range(len(high_dets)))
        if track_ids and high_dets:
            t_boxes = np.array(
                [
                    [
                        self._tracks[tid].bbox.x1,
                        self._tracks[tid].bbox.y1,
                        self._tracks[tid].bbox.x2,
                        self._tracks[tid].bbox.y2,
                    ]
                    for tid in track_ids
                ],
                dtype=np.float32,
            )
            d_boxes = np.array(
                [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in high_dets],
                dtype=np.float32,
            )
            iou = _compute_iou_matrix(t_boxes, d_boxes)
            for r, tid in enumerate(track_ids):
                for c, det in enumerate(high_dets):
                    if self._tracks[tid].class_name != det.class_name:
                        iou[r, c] = 0.0

            matches, _, unmatched_high_indices = _greedy_match(iou, self.match_iou_thresh)
            for r, c in matches:
                tid = track_ids[r]
                self._update_slot(self._tracks[tid], high_dets[c], timestamp)
                matched_track_ids.add(tid)

        # Stage 2: Associate low-confidence detections with remaining unmatched tracks.
        remaining_tids = [tid for tid in track_ids if tid not in matched_track_ids]
        if remaining_tids and low_dets:
            t_boxes = np.array(
                [
                    [
                        self._tracks[tid].bbox.x1,
                        self._tracks[tid].bbox.y1,
                        self._tracks[tid].bbox.x2,
                        self._tracks[tid].bbox.y2,
                    ]
                    for tid in remaining_tids
                ],
                dtype=np.float32,
            )
            d_boxes = np.array(
                [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in low_dets],
                dtype=np.float32,
            )
            iou = _compute_iou_matrix(t_boxes, d_boxes)
            for r, tid in enumerate(remaining_tids):
                for c, det in enumerate(low_dets):
                    if self._tracks[tid].class_name != det.class_name:
                        iou[r, c] = 0.0

            matches_low, _, _ = _greedy_match(iou, self.match_iou_thresh)
            for r, c in matches_low:
                tid = remaining_tids[r]
                self._update_slot(self._tracks[tid], low_dets[c], timestamp)
                matched_track_ids.add(tid)

        # Increment lost counter for unmatched tracks and expire stale ones.
        expired_ids: list[int] = []
        for tid, slot in self._tracks.items():
            if tid not in matched_track_ids:
                slot.lost_frames += 1
                if slot.lost_frames > self.max_lost_frames:
                    expired_ids.append(tid)
        for tid in expired_ids:
            del self._tracks[tid]

        # Spawn new tracks for unmatched high-confidence detections.
        for det_idx in unmatched_high_indices:
            new_slot = self._create_slot(high_dets[det_idx], timestamp)
            matched_track_ids.add(new_slot.track_id)

        active: list[TrackedObject] = []
        for tid in sorted(matched_track_ids):
            slot = self._tracks[tid]
            active.append(
                TrackedObject(
                    track_id=slot.track_id,
                    class_id=slot.class_id,
                    class_name=slot.class_name,
                    bbox=slot.bbox,
                    confidence=slot.confidence,
                    velocity_px_s=slot.velocity_px_s,
                    speed_px_s=slot.speed_px_s,
                    age_frames=slot.age_frames,
                    first_seen_ts=slot.first_seen_ts,
                    last_seen_ts=slot.last_seen_ts,
                )
            )
        return active
