"""Shared fixtures: an isolated data dir with a tiny synthetic catalog.

The synthetic catalog mimics the public one (same columns, five categories,
article type + colour labels) with flat-colour shapes, so the whole pipeline
(train, export, register, serve, feedback, retrain) runs in seconds on CPU
without any download.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from wearabout.catalog import _write, split_of

COLOURS = {"Red": (200, 30, 30), "Blue": (30, 60, 200), "Black": (20, 20, 20), "Green": (30, 160, 60)}
TYPES = {"topwear": "Tshirts", "bottomwear": "Jeans", "footwear": "Casual Shoes", "eyewear": "Sunglasses",
         "handbag": "Handbags"}
SHAPES = {"topwear": "rect", "bottomwear": "tall", "footwear": "wide", "eyewear": "ellipse", "handbag": "square"}


def draw(category: str, colour: str, rng: np.random.Generator) -> Image.Image:
    img = Image.new("RGB", (48, 64), (255, 255, 255))
    d = ImageDraw.Draw(img)
    rgb = tuple(int(np.clip(c + rng.integers(-20, 20), 0, 255)) for c in COLOURS[colour])
    j = int(rng.integers(-3, 4))
    box = {"rect": (8, 12, 40, 44), "tall": (16, 4, 32, 60), "wide": (4, 36, 44, 52),
           "ellipse": (6, 24, 42, 40), "square": (10, 18, 38, 46)}[SHAPES[category]]
    box = (box[0] + j, box[1] + j, box[2] + j, box[3] + j)
    (d.ellipse if SHAPES[category] == "ellipse" else d.rectangle)(box, fill=rgb)
    return img


def make_catalog(folder, per_combo: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    for cat, at in TYPES.items():
        for colour in COLOURS:
            for _ in range(per_combo):
                item_id = str(10000 + n)
                n += 1
                draw(cat, colour, rng).save(folder / "images" / f"{item_id}.jpg")
                rows.append({"item_id": item_id, "name": f"Test {colour} {at}", "brand": "", "category": cat,
                             "article_type": at, "colour": colour, "gender": ["men", "women", "unisex"][n % 3],
                             "price": np.nan, "product_url": "", "image": f"images/{item_id}.jpg",
                             "split": split_of(item_id)})
    return _write(pd.DataFrame(rows), folder, {"type": "synthetic", "seed": seed})


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Point every setting at a temp dir and use the tiny CPU training config."""
    from wearabout.config import get_settings, reset_settings

    vals = {
        "WEARABOUT_DATA_DIR": str(tmp_path / "data"), "BACKBONE": "tiny", "IMG_SIZE": "32", "EPOCHS": "2",
        "FINETUNE_EPOCHS": "1", "BATCH_SIZE": "16", "TRAIN_DEVICE": "cpu", "TRAIN_WORKERS": "0",
        "FEEDBACK_TRIGGER": "4", "TRIGGER_COOLDOWN_MINUTES": "0", "ADMIN_TOKEN": "test-token",
        "MLFLOW_TRACKING_URI": "", "STORE_QUERY_CROPS": "1", "GATE_MIN_GAIN": "-1", "GATE_MAX_CATEGORY_DROP": "1", "GATE_TOLERANCE": "1",
        "MLFLOW_DISABLE_AGENT_HINT": "1", "KEEP_MODEL_VERSIONS": "1",
    }
    for k, v in vals.items():
        monkeypatch.setenv(k, v)
    reset_settings()
    s = get_settings()
    s.ensure_dirs()
    make_catalog(s.public_dir)
    yield s
    reset_settings()


@pytest.fixture()
def sample_image_bytes():
    import io

    buf = io.BytesIO()
    draw("topwear", "Red", np.random.default_rng(1)).resize((96, 128)).save(buf, format="JPEG")
    return buf.getvalue()


os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
