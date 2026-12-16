"""Unified VLM client adapters: MockVLM, GeminiVLM, and OllamaVLM."""

from __future__ import annotations

import base64
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agent.schemas import (
    CandidateEvent,
    IncidentReport,
    Severity,
    ToolStep,
    TriggerType,
    VLMDecisionTurn,
    VLMToolCall,
    Verdict,
)


def _classify_hsv_color(bgr_image: np.ndarray) -> str:
    """Estimate dominant non-background color label from a BGR image crop."""
    if bgr_image.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    fg_mask = hsv[:, :, 2] > 40
    pixels = hsv[fg_mask] if np.any(fg_mask) else hsv.reshape(-1, 3)

    mean_sat = float(np.mean(pixels[:, 1]))
    mean_val = float(np.mean(pixels[:, 2]))
    if mean_sat < 35.0:
        return "dark" if mean_val < 110.0 else "light"

    hue = float(np.median(pixels[:, 0]))
    if hue < 10 or hue >= 165:
        return "red"
    if hue < 25:
        return "orange"
    if hue < 38:
        return "yellow"
    if hue < 85:
        return "green"
    if hue < 130:
        return "blue"
    return "purple"

_SYSTEM_PROMPT = """You are the StreamWatch Tier 2 Security Investigator.
You receive a CandidateEvent from Tier 1 and may call up to 4 tool steps using:
- sample_key_frames(event_id, window_sec, n_frames)
- zoom_crop_track(event_id, track_id, frame_idx, padding)
- rewind_context(event_id, seconds_before, n_frames)
- get_track_kinematics(event_id, track_id)
- check_site_policy(zone_id, timestamp_iso)

Return strictly valid JSON matching VLMDecisionTurn:
{
  "action": "call_tools" | "final_verdict",
  "tool_calls": [{"tool_name": "...", "arguments": {...}, "rationale": "..."}],
  "report": {
    "event_id": "...",
    "verdict": "ESCALATE" | "WATCH" | "DISMISS",
    "severity": "low" | "medium" | "high" | "critical",
    "confidence": 0.0-1.0,
    "summary": "2 concise factual sentences",
    "evidence_reasoning": "Cite exact tool observations",
    "false_alarm_reason": "Required if DISMISS else null",
    "recommended_action": "...",
    "tags": ["..."]
  }
}"""


class BaseVLMClient(ABC):
    """Abstract interface for Tier 2 VLM decision-making and visual Q&A."""

    provider_name: str = "base"

    @abstractmethod
    def decide_next_step(
        self,
        event: CandidateEvent,
        tool_steps: list[ToolStep],
        tool_results: list[dict[str, Any]],
        image_paths: list[str],
        remaining_steps: int,
    ) -> VLMDecisionTurn:
        """Choose next tool calls or emit final IncidentReport."""

    @abstractmethod
    def answer_visual_question(
        self,
        question: str,
        image_paths: list[str],
        context_text: str,
    ) -> str:
        """Inspect saved keyframe/crop images to answer a fine-grained visual question."""


class MockVLM(BaseVLMClient):
    """Deterministic offline VLM that exercises multi-step tools and produces grounded verdicts."""

    provider_name = "mock"

    def decide_next_step(
        self,
        event: CandidateEvent,
        tool_steps: list[ToolStep],
        tool_results: list[dict[str, Any]],
        image_paths: list[str],
        remaining_steps: int,
    ) -> VLMDecisionTurn:
        del image_paths
        called_names = [step.tool_name for step in tool_steps]

        if remaining_steps > 0 and len(tool_steps) == 0:
            if event.trigger_type == TriggerType.ZONE_INTRUSION:
                calls = [
                    VLMToolCall(
                        tool_name="check_site_policy",
                        arguments={
                            "zone_id": event.zone_id,
                            "timestamp_iso": event.timestamp_iso,
                        },
                        rationale="Verify whether an authorized schedule applies.",
                    ),
                    VLMToolCall(
                        tool_name="zoom_crop_track",
                        arguments={
                            "event_id": event.event_id,
                            "track_id": event.primary_track_id,
                        },
                        rationale="Inspect intruder visual appearance at full resolution.",
                    ),
                ]
            elif event.trigger_type == TriggerType.UNATTENDED_OBJECT:
                calls = [
                    VLMToolCall(
                        tool_name="rewind_context",
                        arguments={
                            "event_id": event.event_id,
                            "seconds_before": 12.0,
                            "n_frames": 4,
                        },
                        rationale="Check pre-trigger history for person who left the object.",
                    ),
                    VLMToolCall(
                        tool_name="zoom_crop_track",
                        arguments={
                            "event_id": event.event_id,
                            "track_id": event.primary_track_id,
                        },
                        rationale="Inspect unattended object color and shape.",
                    ),
                ]
            else:
                calls = [
                    VLMToolCall(
                        tool_name="get_track_kinematics",
                        arguments={
                            "event_id": event.event_id,
                            "track_id": event.primary_track_id,
                        },
                        rationale="Inspect speed and aspect-ratio trajectory.",
                    ),
                    VLMToolCall(
                        tool_name="sample_key_frames",
                        arguments={
                            "event_id": event.event_id,
                            "window_sec": 6.0,
                            "n_frames": 4,
                        },
                        rationale="Sample frames around trigger timestamp.",
                    ),
                ]
            return VLMDecisionTurn(action="call_tools", tool_calls=calls)

        if remaining_steps > 0 and "get_track_kinematics" not in called_names:
            return VLMDecisionTurn(
                action="call_tools",
                tool_calls=[
                    VLMToolCall(
                        tool_name="get_track_kinematics",
                        arguments={
                            "event_id": event.event_id,
                            "track_id": event.primary_track_id,
                        },
                        rationale="Gather quantitative track kinematics before verdict.",
                    )
                ],
            )

        if remaining_steps > 0 and "sample_key_frames" not in called_names:
            return VLMDecisionTurn(
                action="call_tools",
                tool_calls=[
                    VLMToolCall(
                        tool_name="sample_key_frames",
                        arguments={
                            "event_id": event.event_id,
                            "window_sec": 6.0,
                            "n_frames": 3,
                        },
                        rationale="Capture visual keyframe timeline for evidence.",
                    )
                ],
            )

        policy_res = next(
            (r for r in tool_results if "authorized_window_active" in r), None
        )
        zoom_res = next((r for r in tool_results if "dominant_color" in r), None)
        kin_res = next((r for r in tool_results if "dwell_sec" in r), None)
        rewind_res = next((r for r in tool_results if "person_present_earlier" in r), None)

        tags = [
            t
            for t in [event.zone_id, event.trigger_type.value, *event.detected_classes]
            if t
        ]
        if zoom_res and zoom_res.get("dominant_color"):
            tags.append(str(zoom_res["dominant_color"]))

        if (
            event.trigger_type == TriggerType.ZONE_INTRUSION
            and policy_res is not None
            and policy_res.get("authorized_window_active") is True
        ):
            windows = policy_res.get("matching_windows", [])
            win_str = ", ".join(windows) if windows else "authorized schedule"
            tags.append("authorized_schedule")
            report = IncidentReport(
                event_id=event.event_id,
                verdict=Verdict.DISMISS,
                severity=Severity.LOW,
                confidence=0.93,
                summary=(
                    f"Track {event.primary_track_id} entered {event.zone_id or 'monitored zone'} "
                    f"during an active authorized schedule ({win_str}). "
                    f"Event dismissed as routine authorized activity."
                ),
                evidence_reasoning=(
                    f"check_site_policy confirmed active window(s) {windows}; "
                    f"kinematics dwell={kin_res.get('dwell_sec', 'n/a') if kin_res else 'n/a'}s."
                ),
                false_alarm_reason=f"Authorized schedule active: {win_str}.",
                recommended_action="No action required; log routine entry.",
                tags=tags,
            )
            return VLMDecisionTurn(action="final_verdict", report=report)

        if event.trigger_type == TriggerType.FALL_ANOMALY:
            verdict = Verdict.ESCALATE
            severity = Severity.CRITICAL
            action = "Dispatch medical or security responder immediately."
        elif event.trigger_type == TriggerType.NEAR_MISS_PROXIMITY:
            verdict = Verdict.ESCALATE
            severity = Severity.HIGH
            action = "Alert traffic safety and review intersection footage."
        elif event.trigger_type == TriggerType.UNATTENDED_OBJECT:
            verdict = Verdict.ESCALATE
            severity = Severity.HIGH
            action = "Inspect unattended item in person and verify owner."
        else:
            verdict = Verdict.ESCALATE
            severity = Severity.HIGH
            action = "Dispatch security to verify unauthorized zone entry."

        color_note = (
            f"dominant_color={zoom_res['dominant_color']}"
            if zoom_res and "dominant_color" in zoom_res
            else "visual_crop=n/a"
        )
        kin_note = (
            f"dwell={kin_res.get('dwell_sec', 0)}s, avg_speed={kin_res.get('avg_speed_px_s', 0)}px/s"
            if kin_res
            else "kinematics=n/a"
        )
        rewind_note = (
            f", person_present_earlier={rewind_res.get('person_present_earlier')}"
            if rewind_res
            else ""
        )

        report = IncidentReport(
            event_id=event.event_id,
            verdict=verdict,
            severity=severity,
            confidence=0.9,
            summary=(
                f"{event.trigger_reason}. "
                f"Multi-step investigation confirmed {event.trigger_type.value} in {event.zone_id or 'scene'}."
            ),
            evidence_reasoning=(
                f"Verified via {len(tool_steps)} tool steps: {color_note}; {kin_note}{rewind_note}."
            ),
            false_alarm_reason=None,
            recommended_action=action,
            tags=tags,
        )
        return VLMDecisionTurn(action="final_verdict", report=report)

    def answer_visual_question(
        self,
        question: str,
        image_paths: list[str],
        context_text: str,
    ) -> str:
        observed_colors: list[str] = []
        for raw_path in image_paths[:3]:
            p = Path(raw_path)
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    observed_colors.append(_classify_hsv_color(img))
        color_desc = observed_colors[0] if observed_colors else "unknown"
        return (
            f"Visual re-inspection of {len(observed_colors)} stored frame(s) for "
            f"'{question}' indicates dominant object color '{color_desc}'. "
            f"Context: {context_text}"
        )


class GeminiVLM(BaseVLMClient):
    """Google Gemini multimodal VLM adapter using google-genai."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
    ) -> None:
        from google import genai

        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiVLM")
        self.model = model
        self.client = genai.Client(api_key=resolved_key)

    def _load_image_parts(self, image_paths: list[str]) -> list[Any]:
        from google.genai import types

        parts: list[Any] = []
        for raw_path in image_paths[:4]:
            p = Path(raw_path)
            if p.exists():
                parts.append(
                    types.Part.from_bytes(
                        data=p.read_bytes(),
                        mime_type="image/jpeg",
                    )
                )
        return parts

    def decide_next_step(
        self,
        event: CandidateEvent,
        tool_steps: list[ToolStep],
        tool_results: list[dict[str, Any]],
        image_paths: list[str],
        remaining_steps: int,
    ) -> VLMDecisionTurn:
        from google.genai import types

        prompt = (
            f"{_SYSTEM_PROMPT}\n\n"
            f"Remaining tool steps: {remaining_steps}\n"
            f"CandidateEvent: {event.model_dump_json()}\n"
            f"Completed ToolSteps: {json.dumps([s.model_dump() for s in tool_steps])}\n"
            f"ToolResults: {json.dumps(tool_results)}"
        )
        contents: list[Any] = [prompt, *self._load_image_parts(image_paths)]
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return VLMDecisionTurn.model_validate_json(response.text)

    def answer_visual_question(
        self,
        question: str,
        image_paths: list[str],
        context_text: str,
    ) -> str:
        prompt = (
            f"Answer concisely based only on the provided video evidence frames and context.\n"
            f"Question: {question}\nContext: {context_text}"
        )
        contents: list[Any] = [prompt, *self._load_image_parts(image_paths)]
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
        )
        return (response.text or "").strip()


class OllamaVLM(BaseVLMClient):
    """Local Ollama multimodal VLM adapter (e.g., qwen2.5vl)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5vl",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @staticmethod
    def _encode_images(image_paths: list[str]) -> list[str]:
        encoded: list[str] = []
        for raw_path in image_paths[:4]:
            p = Path(raw_path)
            if p.exists():
                encoded.append(base64.b64encode(p.read_bytes()).decode("ascii"))
        return encoded

    def decide_next_step(
        self,
        event: CandidateEvent,
        tool_steps: list[ToolStep],
        tool_results: list[dict[str, Any]],
        image_paths: list[str],
        remaining_steps: int,
    ) -> VLMDecisionTurn:
        import httpx

        prompt = (
            f"{_SYSTEM_PROMPT}\n\n"
            f"Remaining tool steps: {remaining_steps}\n"
            f"CandidateEvent: {event.model_dump_json()}\n"
            f"Completed ToolSteps: {json.dumps([s.model_dump() for s in tool_steps])}\n"
            f"ToolResults: {json.dumps(tool_results)}"
        )
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": self._encode_images(image_paths),
                }
            ],
        }
        resp = httpx.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return VLMDecisionTurn.model_validate_json(content)

    def answer_visual_question(
        self,
        question: str,
        image_paths: list[str],
        context_text: str,
    ) -> str:
        import httpx

        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": f"Question: {question}\nContext: {context_text}",
                    "images": self._encode_images(image_paths),
                }
            ],
        }
        resp = httpx.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        return str(resp.json()["message"]["content"]).strip()


def create_vlm_client(provider: str | None = None, **kwargs: Any) -> BaseVLMClient:
    """Factory creating MockVLM, GeminiVLM, or OllamaVLM based on VLM_PROVIDER."""
    selected = (provider or os.getenv("VLM_PROVIDER", "mock")).strip().lower()
    if selected == "mock":
        return MockVLM()
    if selected == "gemini":
        return GeminiVLM(**kwargs)
    if selected == "ollama":
        return OllamaVLM(**kwargs)
    raise ValueError(f"Unknown VLM provider: {selected}")
