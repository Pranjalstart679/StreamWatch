"""Benchmark PyTorch FP32 vs ONNX Runtime FP32, FP16, and INT8 edge inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from edge.detector import ONNXDetector


def _compute_latency_stats(latencies_ms: list[float], total_sec: float) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_fps": round(len(latencies_ms) / max(total_sec, 1e-9), 2),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _benchmark_pytorch_fp32(
    weights: str,
    frames: list[np.ndarray],
    warmup: int,
    imgsz: int,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    model = YOLO(weights)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for frame in frames[:warmup]:
        model.predict(frame, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latencies: list[float] = []
    t_start = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, device=device, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    stats = _compute_latency_stats(latencies, total_sec)
    return {
        "backend": "PyTorch FP32",
        "provider": device_name,
        "peak_cuda_mb": peak_mem_mb,
        **stats,
    }


def _benchmark_onnx_variant(
    label: str,
    model_path: Path,
    frames: list[np.ndarray],
    warmup: int,
    imgsz: int,
) -> dict[str, Any]:
    detector = ONNXDetector(model_path=model_path, imgsz=imgsz)

    for frame in frames[:warmup]:
        detector.detect(frame)

    latencies: list[float] = []
    t_start = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        detector.detect(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start

    stats = _compute_latency_stats(latencies, total_sec)
    return {
        "backend": label,
        "provider": detector.active_provider,
        "peak_cuda_mb": None,
        **stats,
    }


def run_benchmark(
    weights: str = "yolov8n.pt",
    models_dir: str | Path = "models",
    output_dir: str | Path = "eval/results",
    num_frames: int = 500,
    warmup: int = 20,
    imgsz: int = 640,
) -> dict[str, Any]:
    """Run edge detector benchmarks and write JSON + Markdown artifacts."""
    import torch

    rng = np.random.default_rng(123)
    frames = [
        rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        for _ in range(max(num_frames, warmup))
    ]
    bench_frames = frames[:num_frames]

    stem = Path(weights).stem
    m_dir = Path(models_dir)
    results: list[dict[str, Any]] = []

    results.append(_benchmark_pytorch_fp32(weights, bench_frames, warmup, imgsz))

    variants = [
        ("ONNX Runtime FP32", m_dir / f"{stem}_fp32.onnx"),
        ("ONNX Runtime FP16", m_dir / f"{stem}_fp16.onnx"),
        ("ONNX Runtime INT8", m_dir / f"{stem}_int8.onnx"),
    ]
    for label, path in variants:
        if path.exists():
            results.append(_benchmark_onnx_variant(label, path, bench_frames, warmup, imgsz))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    payload = {
        "device": gpu_name,
        "num_frames": num_frames,
        "warmup_frames": warmup,
        "imgsz": imgsz,
        "results": results,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "edge_benchmark.json"
    md_path = out_dir / "edge_benchmark.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Edge Inference Benchmark",
        "",
        f"- Device: {gpu_name}",
        f"- Frames: {num_frames} (warmup: {warmup})",
        f"- Input Resolution: {imgsz}x{imgsz}",
        "",
        "| Backend | Provider | Mean FPS | Mean Latency (ms) | p50 (ms) | p95 (ms) | Peak CUDA (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        cuda_mb = "-" if row["peak_cuda_mb"] is None else f"{row['peak_cuda_mb']:.2f}"
        lines.append(
            f"| {row['backend']} | {row['provider']} | {row['mean_fps']:.2f} | "
            f"{row['mean_ms']:.3f} | {row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {cuda_mb} |"
        )
    md_text = "\n".join(lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark StreamWatch Tier 1 edge models.")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output-dir", default="eval/results")
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    run_benchmark(
        weights=args.weights,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        num_frames=args.frames,
        warmup=args.warmup,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
