"""Shared Pydantic v2 schemas for StreamWatch across all tiers."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class BBox(BaseModel):
    """Axis-aligned 2D bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1e-6)

    @property
    def area(self) -> float:
        return self.width * self.height


class Detection(BaseModel):
    """Single-frame object detection output from Tier 1 detector."""

    bbox: BBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str


class TrackedObject(BaseModel):
    """Persistent multi-object tracker state for an object across frames."""

    track_id: int = Field(ge=1)
    class_id: int = Field(ge=0)
    class_name: str
    bbox: BBox
    confidence: float = Field(ge=0.0, le=1.0)
    velocity_px_s: tuple[float, float] = (0.0, 0.0)
    speed_px_s: float = Field(default=0.0, ge=0.0)
    age_frames: int = Field(default=1, ge=1)
    first_seen_ts: float = Field(default=0.0, ge=0.0)
    last_seen_ts: float = Field(default=0.0, ge=0.0)


class FrameTrackState(BaseModel):
    """Tracked objects and metadata for a single video frame."""

    frame_idx: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    tracks: list[TrackedObject] = Field(default_factory=list)


class TriggerType(StrEnum):
    """Deterministic Tier 1 spatio-temporal anomaly trigger types."""

    ZONE_INTRUSION = "zone_intrusion"
    UNATTENDED_OBJECT = "unattended_object"
    FALL_ANOMALY = "fall_anomaly"
    NEAR_MISS_PROXIMITY = "near_miss_proximity"


class CandidateEvent(BaseModel):
    """Anomaly candidate emitted by Tier 1 TriggerEngine for Tier 2 investigation."""

    event_id: str
    trigger_type: TriggerType
    timestamp: float = Field(ge=0.0)
    timestamp_iso: str
    frame_idx: int = Field(ge=0)
    zone_id: str | None = None
    primary_track_id: int = Field(ge=1)
    secondary_track_id: int | None = None
    detected_classes: list[str] = Field(default_factory=list)
    trigger_reason: str
    trigger_metrics: dict[str, Any] = Field(default_factory=dict)
    snapshot_bbox: BBox


class EvidenceArtifact(BaseModel):
    """Visual evidence artifact saved during Tier 2 tool execution."""

    artifact_id: str
    event_id: str
    kind: str
    file_path: str
    frame_idx: int | None = None
    timestamp: float | None = None
    description: str = ""


class ToolStep(BaseModel):
    """Auditable record of a single Tier 2 investigator tool invocation."""

    step_index: int = Field(ge=0)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    artifacts_created: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)


class Verdict(StrEnum):
    """Final Tier 2 investigator disposition."""

    ESCALATE = "ESCALATE"
    WATCH = "WATCH"
    DISMISS = "DISMISS"


class Severity(StrEnum):
    """Incident severity classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentReport(BaseModel):
    """Structured final investigation report produced by Tier 2."""

    event_id: str
    verdict: Verdict
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence_reasoning: str
    false_alarm_reason: str | None = None
    recommended_action: str = ""
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dismiss_reason(self) -> IncidentReport:
        if self.verdict == Verdict.DISMISS:
            if not self.false_alarm_reason or not self.false_alarm_reason.strip():
                raise ValueError(
                    "false_alarm_reason must be non-empty when verdict is DISMISS"
                )
        return self


class VLMToolCall(BaseModel):
    """Single structured tool invocation requested by a VLM."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class VLMDecisionTurn(BaseModel):
    """Structured VLM decision: either invoke tools or emit final IncidentReport."""

    action: Literal["call_tools", "final_verdict"]
    tool_calls: list[VLMToolCall] = Field(default_factory=list)
    report: IncidentReport | None = None


class InvestigatedIncident(BaseModel):
    """Complete investigated incident combining Tier 1 event, Tier 2 trace, and verdict."""

    event: CandidateEvent
    report: IncidentReport
    tool_steps: list[ToolStep] = Field(default_factory=list)
    artifacts: list[EvidenceArtifact] = Field(default_factory=list)
    clip_path: str | None = None
    investigation_latency_ms: float = Field(default=0.0, ge=0.0)
    vlm_provider: str = "mock"


class Citation(BaseModel):
    """Timestamped video episode citation returned by Ask-Your-Video."""

    event_id: str
    timestamp: float = Field(ge=0.0)
    timestamp_iso: str
    zone_id: str | None = None
    verdict: Verdict
    severity: Severity
    summary: str
    clip_path: str | None = None
    thumbnail_path: str | None = None
    score: float = 0.0


class AskVideoResponse(BaseModel):
    """Grounded natural-language response from EpisodicMemoryService."""

    query: str
    answer: str
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    visual_reinspection_used: bool = False
    citations: list[Citation] = Field(default_factory=list)
