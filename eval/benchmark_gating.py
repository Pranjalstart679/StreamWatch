"""Benchmark VLM call savings and false-alarm reduction across 24 labeled clips."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from agent.investigator_graph import InvestigatorAgent
from agent.schemas import BBox, Detection, Verdict
from agent.tools import InvestigatorToolbox
from agent.vlm_client import MockVLM
from edge.detector import MockDetector
from edge.pipeline import EdgePipeline
from edge.ring_buffer import VideoRingBuffer
from edge.tracker import ByteTracker
from edge.triggers import TriggerEngine
from memory.clip_store import ClipStore


@dataclass
class LabeledClip:
    clip_id: str
    is_anomaly: bool
    category: str
    base_ts: float
    duration_sec: float
    fps: float
    scripted: dict[int, list[Detection]]


def _build_clip_corpus() -> list[LabeledClip]:
    """Construct 24 deterministic 15s clips (12 anomalies, 12 benign confounders)."""
    clips: list[LabeledClip] = []
    fps = 10.0
    duration_sec = 15.0
    n_frames = int(fps * duration_sec)

    # Monday 14:30 UTC (outside patrol/delivery windows) vs 02:30 UTC (patrol) vs 08:30 UTC (delivery).
    ts_unauth = datetime(2026, 12, 14, 14, 30, 0, tzinfo=timezone.utc).timestamp()
    ts_patrol = datetime(2026, 12, 14, 2, 30, 0, tzinfo=timezone.utc).timestamp()
    ts_delivery = datetime(2026, 12, 14, 8, 30, 0, tzinfo=timezone.utc).timestamp()

    # 1-4: Unauthorized vault intrusions (True Anomaly)
    for i in range(4):
        scripted = {
            f: [
                Detection(
                    bbox=BBox(x1=900, y1=220, x2=970, y2=400),
                    confidence=0.92,
                    class_id=0,
                    class_name="person",
                )
            ]
            for f in range(10, 80)
        }
        clips.append(
            LabeledClip(
                clip_id=f"anomaly_vault_{i}",
                is_anomaly=True,
                category="unauthorized_vault",
                base_ts=ts_unauth + i * 200.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    # 5-8: Unattended backpacks in lobby (True Anomaly)
    for i in range(4):
        scripted: dict[int, list[Detection]] = {}
        for f in range(10, n_frames):
            dets = [
                Detection(
                    bbox=BBox(x1=300, y1=420, x2=350, y2=475),
                    confidence=0.89,
                    class_id=24,
                    class_name="backpack",
                )
            ]
            if f < 30:
                dets.append(
                    Detection(
                        bbox=BBox(x1=240, y1=320, x2=310, y2=490),
                        confidence=0.93,
                        class_id=0,
                        class_name="person",
                    )
                )
            scripted[f] = dets
        clips.append(
            LabeledClip(
                clip_id=f"anomaly_bag_{i}",
                is_anomaly=True,
                category="unattended_bag",
                base_ts=ts_unauth + (i + 4) * 200.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    # 9-12: Person falls in lobby (True Anomaly)
    for i in range(4):
        scripted = {}
        for f in range(10, 25):
            scripted[f] = [
                Detection(
                    bbox=BBox(x1=480, y1=260, x2=540, y2=440),
                    confidence=0.91,
                    class_id=0,
                    class_name="person",
                )
            ]
        for f in range(25, 80):
            scripted[f] = [
                Detection(
                    bbox=BBox(x1=460, y1=340, x2=620, y2=430),
                    confidence=0.90,
                    class_id=0,
                    class_name="person",
                )
            ]
        clips.append(
            LabeledClip(
                clip_id=f"anomaly_fall_{i}",
                is_anomaly=True,
                category="fall_anomaly",
                base_ts=ts_unauth + (i + 8) * 200.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    # 13-16: Authorized nightly security patrol in vault (Benign Confounder -> Tier 1 fires, Tier 2 DISMISSES)
    for i in range(4):
        scripted = {
            f: [
                Detection(
                    bbox=BBox(x1=910, y1=240, x2=980, y2=420),
                    confidence=0.93,
                    class_id=0,
                    class_name="person",
                )
            ]
            for f in range(10, 75)
        }
        clips.append(
            LabeledClip(
                clip_id=f"benign_patrol_{i}",
                is_anomaly=False,
                category="authorized_patrol",
                base_ts=ts_patrol + i * 100.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    # 17-20: Authorized morning delivery in loading bay (Benign Confounder -> Tier 1 fires, Tier 2 DISMISSES)
    for i in range(4):
        scripted = {
            f: [
                Detection(
                    bbox=BBox(x1=220, y1=100, x2=290, y2=260),
                    confidence=0.91,
                    class_id=0,
                    class_name="person",
                )
            ]
            for f in range(10, 110)
        }
        clips.append(
            LabeledClip(
                clip_id=f"benign_delivery_{i}",
                is_anomaly=False,
                category="authorized_delivery",
                base_ts=ts_delivery + i * 100.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    # 21-24: Accompanied backpack in lobby (Benign -> Tier 1 Gate stays silent)
    for i in range(4):
        scripted = {
            f: [
                Detection(
                    bbox=BBox(x1=300, y1=420, x2=350, y2=475),
                    confidence=0.89,
                    class_id=24,
                    class_name="backpack",
                ),
                Detection(
                    bbox=BBox(x1=260, y1=320, x2=320, y2=490),
                    confidence=0.94,
                    class_id=0,
                    class_name="person",
                ),
            ]
            for f in range(10, 120)
        }
        clips.append(
            LabeledClip(
                clip_id=f"benign_accompanied_bag_{i}",
                is_anomaly=False,
                category="accompanied_bag",
                base_ts=ts_unauth + (i + 12) * 200.0,
                duration_sec=duration_sec,
                fps=fps,
                scripted=scripted,
            )
        )

    return clips


def _metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = fp / max(fp + tn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(far, 4),
    }


def run_gating_benchmark(output_dir: str | Path = "eval/results") -> dict[str, Any]:
    """Run Baseline A (1 FPS VLM), Baseline B (Tier 1 only), and StreamWatch."""
    clips = _build_clip_corpus()
    total_video_sec = sum(c.duration_sec for c in clips)
    naive_1fps_vlm_calls = int(round(total_video_sec))

    t1_tp = t1_fp = t1_fn = t1_tn = 0
    sw_tp = sw_fp = sw_fn = sw_tn = 0
    streamwatch_vlm_calls = 0
    latencies_ms: list[float] = []

    blank_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        clip_store = ClipStore(base_dir=Path(tmp))
        for clip in clips:
            buf = VideoRingBuffer(max_duration_sec=60.0, buffer_fps=10.0, store_all_frames=True)
            pipeline = EdgePipeline(
                detector=MockDetector(scripted_detections=clip.scripted),
                tracker=ByteTracker(),
                ring_buffer=buf,
                trigger_engine=TriggerEngine.from_yaml("configs/zones.yaml"),
            )
            agent = InvestigatorAgent(
                toolbox=InvestigatorToolbox(ring_buffer=buf, clip_store=clip_store),
                vlm_client=MockVLM(),
                max_steps=4,
            )

            triggered_events = []
            n_frames = int(round(clip.duration_sec * clip.fps))
            for f_idx in range(n_frames):
                ts = clip.base_ts + (f_idx / clip.fps)
                _, evts = pipeline.process_frame(blank_frame, frame_idx=f_idx, timestamp=ts)
                triggered_events.extend(evts)

            tier1_positive = len(triggered_events) > 0
            if clip.is_anomaly:
                if tier1_positive:
                    t1_tp += 1
                else:
                    t1_fn += 1
            else:
                if tier1_positive:
                    t1_fp += 1
                else:
                    t1_tn += 1

            sw_positive = False
            for evt in triggered_events:
                inc = agent.investigate(evt, export_clip=False)
                streamwatch_vlm_calls += max(1, len(inc.tool_steps) + 1)
                latencies_ms.append(inc.investigation_latency_ms)
                if inc.report.verdict in {Verdict.ESCALATE, Verdict.WATCH}:
                    sw_positive = True

            if clip.is_anomaly:
                if sw_positive:
                    sw_tp += 1
                else:
                    sw_fn += 1
            else:
                if sw_positive:
                    sw_fp += 1
                else:
                    sw_tn += 1

    t1_stats = _metrics(t1_tp, t1_fp, t1_fn, t1_tn)
    sw_stats = _metrics(sw_tp, sw_fp, sw_fn, sw_tn)

    vlm_reduction_pct = round(
        (1.0 - (streamwatch_vlm_calls / max(naive_1fps_vlm_calls, 1))) * 100.0, 2
    )
    far_reduction_pct = round(
        (1.0 - (sw_stats["false_alarm_rate"] / max(t1_stats["false_alarm_rate"], 1e-9))) * 100.0,
        2,
    )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    payload = {
        "num_clips": len(clips),
        "total_video_sec": total_video_sec,
        "naive_1fps_vlm_calls": naive_1fps_vlm_calls,
        "streamwatch_vlm_calls": streamwatch_vlm_calls,
        "vlm_call_reduction_pct": vlm_reduction_pct,
        "false_alarm_reduction_pct": far_reduction_pct,
        "median_investigation_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_investigation_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "tier1_only": t1_stats,
        "streamwatch": sw_stats,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "gating_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Event-Gating & False-Alarm Reduction Benchmark",
        "",
        f"- Clips evaluated: {len(clips)} ({total_video_sec:.0f}s total video at 10 FPS)",
        f"- VLM Call Reduction vs 1-FPS Baseline: {vlm_reduction_pct:.2f}% ({streamwatch_vlm_calls} vs {naive_1fps_vlm_calls} calls)",
        f"- False-Alarm Rate Reduction vs Tier 1 Rules Only: {far_reduction_pct:.2f}%",
        f"- Investigation Latency (MockVLM + Tools): p50={payload['median_investigation_ms']:.2f} ms, p95={payload['p95_investigation_ms']:.2f} ms",
        "",
        "| System | VLM Calls | Precision | Recall | F1 | False-Alarm Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Baseline A (Naive 1-FPS VLM) | {naive_1fps_vlm_calls} | - | - | - | - |",
        f"| Baseline B (Tier 1 Rules Only) | 0 | {t1_stats['precision']:.4f} | {t1_stats['recall']:.4f} | {t1_stats['f1']:.4f} | {t1_stats['false_alarm_rate']:.4f} |",
        f"| StreamWatch (Tier 1 + Tier 2) | {streamwatch_vlm_calls} | {sw_stats['precision']:.4f} | {sw_stats['recall']:.4f} | {sw_stats['f1']:.4f} | {sw_stats['false_alarm_rate']:.4f} |",
    ]
    md_text = "\n".join(lines) + "\n"
    with open(out_dir / "gating_benchmark.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StreamWatch event-gating benchmark.")
    parser.add_argument("--output-dir", default="eval/results")
    args = parser.parse_args()
    run_gating_benchmark(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
