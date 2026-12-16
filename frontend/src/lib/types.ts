export type Verdict = "ESCALATE" | "WATCH" | "DISMISS";
export type Severity = "low" | "medium" | "high" | "critical";

export interface TelemetryMetrics {
  source_mode: string;
  frames_processed: number;
  fps: number;
  active_tracks: number;
  events_triggered: number;
  incidents_investigated: number;
  vlm_calls_made: number;
  naive_1fps_baseline_calls: number;
  vlm_savings_pct: number;
  verdict_counts: Record<Verdict, number>;
  vlm_provider: string;
}

export interface ZoneDefinition {
  zone_id: string;
  polygon: number[][];
  restricted: boolean;
  loiter_dwell_sec: number;
}

export interface StreamPacket {
  type: "telemetry_frame";
  frame_idx: number;
  timestamp: number;
  jpeg_base64: string;
  tracks: Array<{
    track_id: number;
    class_name: string;
    speed_px_s: number;
  }>;
  zones: ZoneDefinition[];
  telemetry: TelemetryMetrics;
}

export interface ToolStepItem {
  step_index: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  result_summary: string;
  artifacts_created: string[];
  latency_ms: number;
}

export interface ArtifactUrlItem {
  artifact_id: string;
  kind: string;
  description: string;
  url: string;
}

export interface IncidentItem {
  event: {
    event_id: string;
    trigger_type: string;
    timestamp: number;
    timestamp_iso: string;
    frame_idx: number;
    zone_id: string | null;
    primary_track_id: number;
    secondary_track_id: number | null;
    detected_classes: string[];
    trigger_reason: string;
  };
  report: {
    event_id: string;
    verdict: Verdict;
    severity: Severity;
    confidence: number;
    summary: string;
    evidence_reasoning: string;
    false_alarm_reason: string | null;
    recommended_action: string;
    tags: string[];
  };
  tool_steps: ToolStepItem[];
  clip_url: string | null;
  artifact_urls: ArtifactUrlItem[];
  investigation_latency_ms: number;
  vlm_provider: string;
}

export interface CitationItem {
  event_id: string;
  timestamp: number;
  timestamp_iso: string;
  zone_id: string | null;
  verdict: Verdict;
  severity: Severity;
  summary: string;
  clip_url: string | null;
  thumbnail_url: string | null;
  score: number;
}

export interface AskResponse {
  query: string;
  answer: string;
  applied_filters: Record<string, unknown>;
  visual_reinspection_used: boolean;
  citations: CitationItem[];
}
