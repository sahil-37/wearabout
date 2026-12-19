"""YOLOv5 garment detector served with onnxruntime.

The weights (models/detector/best.onnx) were trained on 472 hand-annotated
outfit photos with five classes. Preprocessing is the standard YOLOv5
letterbox (aspect-preserving resize + grey padding), which the original
plain-resize code skipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["topwear", "bottomwear", "footwear", "eyewear", "handbag"]


@dataclass
class Detection:
    category: str
    confidence: float
    box: list[float]  # pixel xyxy in the original image


def letterbox(img: Image.Image, size: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to ``size``; returns NCHW float array."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (left, top))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return arr, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Plain greedy non-maximum suppression on xyxy boxes."""
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ious = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ious <= iou]
    return keep


def decode(output: np.ndarray, conf: float, iou: float, ratio: float, pad: tuple[float, float],
           orig_size: tuple[int, int], max_per_class: int = 2) -> list[Detection]:
    """YOLOv5 head output (N, 5 + classes) -> detections in original pixels."""
    pred = output.reshape(-1, output.shape[-1])
    obj = pred[:, 4]
    cls_scores = pred[:, 5:] * obj[:, None]
    cls = cls_scores.argmax(1)
    score = cls_scores.max(1)
    m = score >= conf
    if not m.any():
        return []
    pred, cls, score = pred[m], cls[m], score[m]
    xy, wh = pred[:, :2], pred[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio
    w, h = orig_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

    out: list[Detection] = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        keep = nms(boxes[idx], score[idx], iou)[:max_per_class]
        out += [Detection(CLASSES[int(c)], float(score[idx][k]), boxes[idx][k].round(1).tolist()) for k in keep]
    return sorted(out, key=lambda d: -d.confidence)


class Detector:
    def __init__(self, path: Path, conf: float = 0.35, iou: float = 0.45):
        import onnxruntime as ort

        if not Path(path).exists():
            raise FileNotFoundError(f"detector weights not found at {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.size = int(self.session.get_inputs()[0].shape[2])
        self.conf, self.iou = conf, iou

    def __call__(self, img: Image.Image) -> list[Detection]:
        arr, r, pad = letterbox(img, self.size)
        (out,) = self.session.run(None, {self.input: arr})
        return decode(out, self.conf, self.iou, r, pad, img.size)
