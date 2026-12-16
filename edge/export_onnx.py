"""Export YOLOv8 models to ONNX FP32, FP16 (CUDA), and QDQ INT8 formats."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np


def _make_calibration_reader(input_name: str, imgsz: int, num_samples: int = 16) -> Any:
    """Create an ONNX Runtime static-quantization CalibrationDataReader."""
    from onnxruntime.quantization import CalibrationDataReader

    rng = np.random.default_rng(42)

    class _SyntheticCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._samples = [
                {
                    input_name: rng.random(
                        (1, 3, imgsz, imgsz), dtype=np.float32
                    )
                }
                for _ in range(num_samples)
            ]
            self._index = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._index >= len(self._samples):
                return None
            sample = self._samples[self._index]
            self._index += 1
            return sample

        def rewind(self) -> None:
            self._index = 0

    return _SyntheticCalibrationReader()


def export_yolo_models(
    weights: str = "yolov8n.pt",
    output_dir: str | Path = "models",
    imgsz: int = 640,
    opset: int = 17,
    export_fp16: bool = True,
    export_int8: bool = True,
) -> dict[str, Path]:
    """Export YOLOv8 weights to ONNX FP32, FP16 (if CUDA available), and QDQ INT8."""
    import onnx
    import torch
    from onnxruntime.quantization import (
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )
    from ultralytics import YOLO

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(weights).stem
    exported: dict[str, Path] = {}

    model_fp32 = YOLO(weights)
    raw_fp32_path = Path(
        model_fp32.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            half=False,
            simplify=False,
        )
    )
    fp32_dest = out_dir / f"{stem}_fp32.onnx"
    if raw_fp32_path.resolve() != fp32_dest.resolve():
        shutil.copy2(raw_fp32_path, fp32_dest)
    exported["fp32"] = fp32_dest

    if export_fp16 and torch.cuda.is_available():
        model_fp16 = YOLO(weights)
        raw_fp16_path = Path(
            model_fp16.export(
                format="onnx",
                imgsz=imgsz,
                opset=opset,
                half=True,
                device=0,
                simplify=False,
            )
        )
        fp16_dest = out_dir / f"{stem}_fp16.onnx"
        if raw_fp16_path.resolve() != fp16_dest.resolve():
            shutil.copy2(raw_fp16_path, fp16_dest)
        exported["fp16"] = fp16_dest

    if export_int8:
        preproc_path = out_dir / f"{stem}_fp32_preproc.onnx"
        int8_dest = out_dir / f"{stem}_int8.onnx"

        try:
            quant_pre_process(str(fp32_dest), str(preproc_path), skip_symbolic_shape=True)
            quant_source = preproc_path
        except Exception:
            quant_source = fp32_dest

        onnx_model = onnx.load(str(quant_source))
        input_name = onnx_model.graph.input[0].name
        calib_reader = _make_calibration_reader(input_name=input_name, imgsz=imgsz)

        quantize_static(
            model_input=str(quant_source),
            model_output=str(int8_dest),
            calibration_data_reader=calib_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
        if preproc_path.exists():
            preproc_path.unlink()
        exported["int8"] = int8_dest

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8 models to ONNX variants.")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights path or name")
    parser.add_argument("--output-dir", default="models", help="Directory for exported ONNX files")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input resolution")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--no-fp16", action="store_true", help="Skip FP16 export")
    parser.add_argument("--no-int8", action="store_true", help="Skip INT8 quantization")
    args = parser.parse_args()

    results = export_yolo_models(
        weights=args.weights,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        opset=args.opset,
        export_fp16=not args.no_fp16,
        export_int8=not args.no_int8,
    )
    for variant, path in results.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"Exported {variant}: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
