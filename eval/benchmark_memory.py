"""Benchmark Ask-Your-Video Recall@K, citation accuracy, and visual re-inspection."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agent.schemas import (
    BBox,
    CandidateEvent,
    EvidenceArtifact,
    IncidentReport,
    InvestigatedIncident,
    Severity,
    TriggerType,
    Verdict,
)
from memory.ask_agent import EpisodicMemoryService
from memory.metadata_db import IncidentMetadataDB
from memory.vector_index import EpisodicVectorIndex


def _solid_bgr(color_name: str) -> tuple[int, int, int]:
    palette = {
        "red": (20, 20, 230),
        "orange": (0, 140, 255),
        "blue": (230, 100, 20),
        "green": (40, 200, 40),
        "yellow": (20, 220, 230),
    }
    return palette[color_name]


def run_memory_benchmark(output_dir: str | Path = "eval/results") -> dict[str, Any]:
    """Evaluate 25 natural-language queries over a 20-episode ground-truth corpus."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db = IncidentMetadataDB(tmp_path / "bench.db")
        vec = EpisodicVectorIndex(qdrant_path=":memory:")
        service = EpisodicMemoryService(metadata_db=db, vector_index=vec)

        try:
            episodes = [
                ("ep_01", "zone_b_lobby", TriggerType.UNATTENDED_OBJECT, Verdict.ESCALATE, Severity.HIGH, "Unattended red suitcase left near reception desk.", ["suitcase"], "red"),
                ("ep_02", "zone_b_lobby", TriggerType.UNATTENDED_OBJECT, Verdict.ESCALATE, Severity.HIGH, "Unattended blue backpack abandoned by elevator.", ["backpack"], "blue"),
                ("ep_03", "zone_a_vault", TriggerType.ZONE_INTRUSION, Verdict.ESCALATE, Severity.HIGH, "Unauthorized person entered vault server rack corridor.", ["person"], "orange"),
                ("ep_04", "zone_a_vault", TriggerType.ZONE_INTRUSION, Verdict.DISMISS, Severity.LOW, "Nightly security patrol checked vault door.", ["person"], "blue"),
                ("ep_05", "zone_c_loading_bay", TriggerType.ZONE_INTRUSION, Verdict.DISMISS, Severity.LOW, "Morning delivery driver unloaded freight pallet.", ["person", "truck"], "green"),
                ("ep_06", "zone_b_lobby", TriggerType.FALL_ANOMALY, Verdict.ESCALATE, Severity.CRITICAL, "Visitor collapsed near main lobby staircase.", ["person"], "red"),
                ("ep_07", "zone_c_loading_bay", TriggerType.NEAR_MISS_PROXIMITY, Verdict.ESCALATE, Severity.HIGH, "Forklift near-miss collision with pedestrian in loading bay.", ["person", "truck"], "yellow"),
                ("ep_08", "zone_b_lobby", TriggerType.UNATTENDED_OBJECT, Verdict.WATCH, Severity.MEDIUM, "Small green handbag left on lobby bench.", ["handbag"], "green"),
                ("ep_09", "zone_a_vault", TriggerType.ZONE_INTRUSION, Verdict.ESCALATE, Severity.CRITICAL, "Tailgating breach detected behind vault badge reader.", ["person"], "red"),
                ("ep_10", "zone_c_loading_bay", TriggerType.UNATTENDED_OBJECT, Verdict.ESCALATE, Severity.HIGH, "Unattended orange duffel suitcase near bay gate.", ["suitcase"], "orange"),
                ("ep_11", "zone_b_lobby", TriggerType.ZONE_INTRUSION, Verdict.DISMISS, Severity.LOW, "Evening cleaning crew mopped reception lobby.", ["person"], "blue"),
                ("ep_12", "zone_c_loading_bay", TriggerType.FALL_ANOMALY, Verdict.ESCALATE, Severity.CRITICAL, "Warehouse worker slipped and fell beside dock ramp.", ["person"], "orange"),
                ("ep_13", "zone_b_lobby", TriggerType.NEAR_MISS_PROXIMITY, Verdict.WATCH, Severity.MEDIUM, "Rapid scooter approach toward glass lobby entrance.", ["person", "car"], "yellow"),
                ("ep_14", "zone_a_vault", TriggerType.UNATTENDED_OBJECT, Verdict.ESCALATE, Severity.HIGH, "Toolbox backpack left inside restricted vault vestibule.", ["backpack"], "yellow"),
                ("ep_15", "zone_c_loading_bay", TriggerType.ZONE_INTRUSION, Verdict.ESCALATE, Severity.HIGH, "Unscheduled trespasser climbed loading dock fence.", ["person"], "green"),
                ("ep_16", "zone_b_lobby", TriggerType.FALL_ANOMALY, Verdict.ESCALATE, Severity.CRITICAL, "Elderly visitor fainted near lobby seating area.", ["person"], "blue"),
                ("ep_17", "zone_a_vault", TriggerType.ZONE_INTRUSION, Verdict.DISMISS, Severity.LOW, "Routine patrol officer verified biometric lock.", ["person"], "blue"),
                ("ep_18", "zone_c_loading_bay", TriggerType.NEAR_MISS_PROXIMITY, Verdict.ESCALATE, Severity.HIGH, "Backing box truck nearly struck dock coordinator.", ["person", "truck"], "red"),
                ("ep_19", "zone_b_lobby", TriggerType.UNATTENDED_OBJECT, Verdict.ESCALATE, Severity.HIGH, "Black laptop backpack abandoned at kiosk.", ["backpack"], "orange"),
                ("ep_20", "zone_c_loading_bay", TriggerType.ZONE_INTRUSION, Verdict.DISMISS, Severity.LOW, "Scheduled courier dropped parcel during morning window.", ["person"], "green"),
            ]

            base_ts = 1_700_000_000.0
            for idx, (eid, zone, trig, verd, sev, summary, classes, color) in enumerate(episodes):
                ts = base_ts + idx * 60.0
                img_path = tmp_path / f"{eid}.jpg"
                cv2.imwrite(str(img_path), np.full((64, 64, 3), _solid_bgr(color), dtype=np.uint8))
                clip_path = tmp_path / f"{eid}.mp4"
                clip_path.write_bytes(b"mp4")

                inc = InvestigatedIncident(
                    event=CandidateEvent(
                        event_id=eid,
                        trigger_type=trig,
                        timestamp=ts,
                        timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                        frame_idx=idx * 10,
                        zone_id=zone,
                        primary_track_id=idx + 1,
                        detected_classes=classes,
                        trigger_reason=summary,
                        snapshot_bbox=BBox(x1=10, y1=10, x2=50, y2=50),
                    ),
                    report=IncidentReport(
                        event_id=eid,
                        verdict=verd,
                        severity=sev,
                        confidence=0.92,
                        summary=summary,
                        evidence_reasoning=f"Confirmed {trig.value} in {zone}.",
                        false_alarm_reason="Authorized schedule." if verd == Verdict.DISMISS else None,
                        tags=[zone, trig.value, *classes],
                    ),
                    artifacts=[
                        EvidenceArtifact(
                            artifact_id=f"art_{eid}",
                            event_id=eid,
                            kind="zoom_crop",
                            file_path=str(img_path),
                            frame_idx=idx * 10,
                            timestamp=ts,
                        )
                    ],
                    clip_path=str(clip_path),
                    investigation_latency_ms=5.0,
                )
                service.index_incident(inc)

            queries: list[tuple[str, set[str], str | None]] = [
                ("unattended suitcase near reception desk in lobby", {"ep_01"}, None),
                ("blue backpack abandoned by elevator in lobby", {"ep_02"}, None),
                ("unauthorized person in vault server rack corridor", {"ep_03"}, None),
                ("nightly security patrol in vault dismissed", {"ep_04"}, None),
                ("morning delivery driver freight pallet loading bay", {"ep_05"}, None),
                ("visitor collapsed near lobby staircase", {"ep_06"}, None),
                ("forklift near-miss pedestrian loading bay", {"ep_07"}, None),
                ("green handbag on lobby bench", {"ep_08"}, None),
                ("tailgating breach behind vault badge reader", {"ep_09"}, None),
                ("unattended duffel suitcase near bay gate", {"ep_10"}, None),
                ("cleaning crew mopped reception lobby", {"ep_11"}, None),
                ("warehouse worker slipped dock ramp", {"ep_12"}, None),
                ("scooter approach glass lobby entrance", {"ep_13"}, None),
                ("toolbox backpack inside vault vestibule", {"ep_14"}, None),
                ("trespasser climbed loading dock fence", {"ep_15"}, None),
                ("elderly visitor fainted lobby seating", {"ep_16"}, None),
                ("patrol officer verified biometric lock in vault", {"ep_17"}, None),
                ("backing box truck nearly struck dock coordinator", {"ep_18"}, None),
                ("laptop backpack abandoned at kiosk in lobby", {"ep_19"}, None),
                ("scheduled courier parcel morning window loading bay", {"ep_20"}, None),
                ("What color was the unattended suitcase near reception desk in lobby?", {"ep_01"}, "red"),
                ("What color was the abandoned elevator backpack in lobby?", {"ep_02"}, "blue"),
                ("What color was the handbag on the lobby bench?", {"ep_08"}, "green"),
                ("What color was the unattended duffel suitcase near bay gate?", {"ep_10"}, "orange"),
                ("What color was the toolbox backpack in vault vestibule?", {"ep_14"}, "yellow"),
            ]

            r1 = r3 = r5 = cited_ok = visual_total = visual_ok = 0
            for q_text, expected_ids, expected_color in queries:
                resp = service.ask(q_text, top_k=5)
                returned_ids = [c.event_id for c in resp.citations]
                if returned_ids[:1] and returned_ids[0] in expected_ids:
                    r1 += 1
                if any(eid in expected_ids for eid in returned_ids[:3]):
                    r3 += 1
                if any(eid in expected_ids for eid in returned_ids[:5]):
                    r5 += 1
                if resp.citations and resp.citations[0].clip_path:
                    cited_ok += 1
                if expected_color is not None:
                    visual_total += 1
                    if resp.visual_reinspection_used and expected_color in resp.answer.lower():
                        visual_ok += 1

            n_q = len(queries)
            payload = {
                "num_episodes": len(episodes),
                "num_queries": n_q,
                "recall_at_1": round(r1 / n_q, 4),
                "recall_at_3": round(r3 / n_q, 4),
                "recall_at_5": round(r5 / n_q, 4),
                "grounded_citation_accuracy": round(cited_ok / n_q, 4),
                "visual_reinspection_accuracy": round(visual_ok / max(visual_total, 1), 4),
            }

            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "memory_benchmark.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            lines = [
                "# Episodic Memory (Ask-Your-Video) Benchmark",
                "",
                f"- Indexed Episodes: {len(episodes)}",
                f"- Evaluated Queries: {n_q} ({visual_total} requiring VLM visual re-inspection)",
                "",
                "| Metric | Score |",
                "| --- | ---: |",
                f"| Recall@1 | {payload['recall_at_1']:.4f} |",
                f"| Recall@3 | {payload['recall_at_3']:.4f} |",
                f"| Recall@5 | {payload['recall_at_5']:.4f} |",
                f"| Grounded Citation Accuracy | {payload['grounded_citation_accuracy']:.4f} |",
                f"| Visual Re-Inspection Accuracy | {payload['visual_reinspection_accuracy']:.4f} |",
            ]
            md_text = "\n".join(lines) + "\n"
            with open(out_dir / "memory_benchmark.md", "w", encoding="utf-8") as f:
                f.write(md_text)

            print(md_text)
            return payload
        finally:
            service.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ask-Your-Video retrieval benchmark.")
    parser.add_argument("--output-dir", default="eval/results")
    args = parser.parse_args()
    run_memory_benchmark(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
