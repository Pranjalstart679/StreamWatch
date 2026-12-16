"""Thread-safe rolling ring buffer for video frames and track histories."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from agent.schemas import FrameTrackState, TrackedObject


@dataclass
class BufferedFrame:
    """Single stored frame paired with its tracked object state."""

    frame_idx: int
    timestamp: float
    frame: np.ndarray
    track_state: FrameTrackState


class VideoRingBuffer:
    """Thread-safe rolling buffer keeping recent frames and full track kinematics history."""

    def __init__(
        self,
        max_duration_sec: float = 60.0,
        buffer_fps: float = 10.0,
        store_all_frames: bool = False,
    ) -> None:
        self.max_duration_sec = max_duration_sec
        self.buffer_fps = buffer_fps
        self.store_all_frames = store_all_frames
        self._min_frame_interval = 1.0 / max(buffer_fps, 1e-6)
        self._lock = threading.RLock()
        self._frames: deque[BufferedFrame] = deque()
        self._track_states: deque[FrameTrackState] = deque()
        self._last_stored_frame_ts: float | None = None

    def push(
        self,
        frame_idx: int,
        timestamp: float,
        frame: np.ndarray,
        track_state: FrameTrackState,
    ) -> bool:
        """Push a frame state; stores pixel frame according to buffer_fps or store_all_frames."""
        with self._lock:
            self._track_states.append(track_state)

            stored_pixels = False
            if (
                self.store_all_frames
                or self._last_stored_frame_ts is None
                or (timestamp - self._last_stored_frame_ts) >= self._min_frame_interval - 1e-6
            ):
                self._frames.append(
                    BufferedFrame(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        frame=frame.copy(),
                        track_state=track_state,
                    )
                )
                self._last_stored_frame_ts = timestamp
                stored_pixels = True

            cutoff = timestamp - self.max_duration_sec
            while self._frames and self._frames[0].timestamp < cutoff:
                self._frames.popleft()
            while self._track_states and self._track_states[0].timestamp < cutoff:
                self._track_states.popleft()

            return stored_pixels

    def get_window(self, start_ts: float, end_ts: float) -> list[BufferedFrame]:
        """Return shallow copies of buffered frames within [start_ts, end_ts]."""
        with self._lock:
            return [
                bf
                for bf in self._frames
                if start_ts <= bf.timestamp <= end_ts
            ]

    def get_frame_by_index(self, frame_idx: int) -> BufferedFrame | None:
        """Return buffered frame matching frame_idx if still in the window."""
        with self._lock:
            for bf in self._frames:
                if bf.frame_idx == frame_idx:
                    return bf
            return None

    def get_nearest_frame(self, timestamp: float) -> BufferedFrame | None:
        """Return buffered frame closest in timestamp to the requested time."""
        with self._lock:
            if not self._frames:
                return None
            return min(self._frames, key=lambda bf: abs(bf.timestamp - timestamp))

    def get_track_history(
        self,
        track_id: int,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[tuple[float, int, TrackedObject]]:
        """Return (timestamp, frame_idx, TrackedObject) history for a track_id."""
        with self._lock:
            history: list[tuple[float, int, TrackedObject]] = []
            for state in self._track_states:
                if start_ts is not None and state.timestamp < start_ts:
                    continue
                if end_ts is not None and state.timestamp > end_ts:
                    continue
                for tr in state.tracks:
                    if tr.track_id == track_id:
                        history.append((state.timestamp, state.frame_idx, tr))
                        break
            return history

    def clear(self) -> None:
        """Clear all buffered frames and track states."""
        with self._lock:
            self._frames.clear()
            self._track_states.clear()
            self._last_stored_frame_ts = None

    def stats(self) -> dict[str, float | int]:
        """Return summary statistics of current buffer occupancy."""
        with self._lock:
            if not self._frames:
                return {
                    "buffered_frames": 0,
                    "track_states": len(self._track_states),
                    "duration_sec": 0.0,
                }
            duration = self._frames[-1].timestamp - self._frames[0].timestamp
            return {
                "buffered_frames": len(self._frames),
                "track_states": len(self._track_states),
                "duration_sec": round(duration, 3),
            }
