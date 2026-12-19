"""Image preprocessing shared by training, evaluation and serving.

Keeping one implementation means the serving path feeds the encoder exactly
what it saw at evaluation time (a classic source of train/serve skew).
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def open_image(data: bytes | str) -> Image.Image:
    img = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
    img = ImageOps.exif_transpose(img)  # respect phone-camera rotation
    return img.convert("RGB")


def pad_square(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad to a square on a white background (catalog shots are on white)."""
    w, h = img.size
    side = max(w, h)
    if w == h:
        return img
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def to_array(img: Image.Image, size: int) -> np.ndarray:
    """PIL image -> normalised float32 CHW array for the encoder."""
    img = pad_square(img).resize((size, size), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return arr.transpose(2, 0, 1)


def crop(img: Image.Image, box: list[float], pad: float = 0.08) -> Image.Image:
    """Crop a detection box (pixel xyxy) with a little context around it."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - pad * w), max(0, y1 - pad * h)
    x2, y2 = min(img.width, x2 + pad * w), min(img.height, y2 + pad * h)
    return img.crop((int(x1), int(y1), int(x2), int(y2)))
