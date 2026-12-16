"""Object detectors for Tier 1: ONNX Runtime GPU/CPU and deterministic MockDetector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from agent.schemas import BBox, Detection

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


class BaseDetector(ABC):
    """Abstract detector interface returning per-frame Detection objects."""

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        """Run object detection on a BGR uint8 frame."""


def _letterbox(
    image: np.ndarray, new_shape: tuple[int, int] = (640, 640), color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio."""
    h, w = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / w, target_h / h)
    unpad_w, unpad_h = int(round(w * scale)), int(round(h * scale))
    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (dw, dh)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Vectorized NumPy Non-Maximum Suppression."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thresh]
    return keep


class ONNXDetector(BaseDetector):
    """YOLOv8 ONNX Runtime inference wrapper targeting CUDA or CPU."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        providers: Sequence[str] | None = None,
        allow_directml: bool = False,
        class_names: Sequence[str] = COCO_CLASSES,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.class_names = tuple(class_names)

        available = set(ort.get_available_providers())
        if providers is None:
            preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if allow_directml:
                preferred.insert(1, "DmlExecutionProvider")
        else:
            preferred = list(providers)

        chosen = [p for p in preferred if p in available]
        if not chosen:
            chosen = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), providers=chosen)
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.input_dtype = (
            np.float16 if "float16" in self.input_meta.type.lower() else np.float32
        )

    @property
    def active_provider(self) -> str:
        providers = self.session.get_providers()
        return providers[0] if providers else "CPUExecutionProvider"

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        padded, scale, pad = _letterbox(frame, (self.imgsz, self.imgsz))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        batch = np.ascontiguousarray(chw[None, ...], dtype=np.float32) / 255.0
        if self.input_dtype == np.float16:
            batch = batch.astype(np.float16)
        return batch, scale, pad

    def postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        pad: tuple[float, float],
    ) -> list[Detection]:
        preds = np.asarray(raw_output, dtype=np.float32)
        if preds.ndim == 3:
            preds = preds[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(preds)), class_ids]

        mask = confidences >= self.conf_thresh
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        cx, cy, w, h = (
            boxes_cxcywh[:, 0],
            boxes_cxcywh[:, 1],
            boxes_cxcywh[:, 2],
            boxes_cxcywh[:, 3],
        )
        dw, dh = pad
        x1 = (cx - w / 2.0 - dw) / scale
        y1 = (cy - h / 2.0 - dh) / scale
        x2 = (cx + w / 2.0 - dw) / scale
        y2 = (cy + h / 2.0 - dh) / scale

        orig_h, orig_w = orig_shape
        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        detections: list[Detection] = []

        for cls_id in np.unique(class_ids):
            cls_mask = class_ids == cls_id
            cls_boxes = boxes_xyxy[cls_mask]
            cls_scores = confidences[cls_mask]
            keep = _nms_boxes(cls_boxes, cls_scores, self.iou_thresh)
            cls_name = (
                self.class_names[int(cls_id)]
                if int(cls_id) < len(self.class_names)
                else f"class_{int(cls_id)}"
            )
            for idx in keep:
                bx1, by1, bx2, by2 = cls_boxes[idx].tolist()
                if bx2 <= bx1 or by2 <= by1:
                    continue
                detections.append(
                    Detection(
                        bbox=BBox(x1=bx1, y1=by1, x2=bx2, y2=by2),
                        confidence=float(cls_scores[idx]),
                        class_id=int(cls_id),
                        class_name=cls_name,
                    )
                )

        return detections

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        del frame_idx
        batch, scale, pad = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: batch})
        return self.postprocess(outputs[0], frame.shape[:2], scale, pad)


class MockDetector(BaseDetector):
    """Deterministic detector for offline CPU tests and synthetic scenes."""

    def __init__(
        self,
        scripted_detections: dict[int, list[Detection]] | None = None,
        callback: Callable[[np.ndarray, int], list[Detection]] | None = None,
    ) -> None:
        self._scripted = scripted_detections or {}
        self._callback = callback

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        if self._callback is not None:
            return self._callback(frame, frame_idx)
        return list(self._scripted.get(frame_idx, []))
