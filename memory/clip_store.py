"""Disk storage for MP4 evidence clips and JPEG visual artifacts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from edge.ring_buffer import VideoRingBuffer


class ClipStore:
    """Manages saved JPEG evidence crops/keyframes and MP4 event clips on disk."""

    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.clips_dir = self.base_dir / "clips"
        self.artifacts_dir = self.base_dir / "artifacts"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def save_jpeg(
        self,
        event_id: str,
        name: str,
        image_bgr: np.ndarray,
        quality: int = 90,
    ) -> Path:
        """Save a BGR image as a JPEG artifact under data/artifacts/{event_id}_{name}.jpg."""
        safe_name = name.replace("/", "_").replace("\\", "_")
        out_path = self.artifacts_dir / f"{event_id}_{safe_name}.jpg"
        cv2.imwrite(
            str(out_path),
            image_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        return out_path

    def export_event_clip(
        self,
        event_id: str,
        ring_buffer: VideoRingBuffer,
        trigger_ts: float,
        pre_sec: float = 8.0,
        post_sec: float = 4.0,
        fps: float = 10.0,
    ) -> Path | None:
        """Export buffered frames around trigger_ts to data/clips/{event_id}.mp4."""
        frames = ring_buffer.get_window(trigger_ts - pre_sec, trigger_ts + post_sec)
        if not frames:
            return None

        first_frame = frames[0].frame
        height, width = first_frame.shape[:2]
        out_path = self.clips_dir / f"{event_id}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            return None

        try:
            for bf in frames:
                img = bf.frame
                if img.shape[0] != height or img.shape[1] != width:
                    img = cv2.resize(img, (width, height))
                writer.write(img)
        finally:
            writer.release()

        return out_path if out_path.exists() else None
