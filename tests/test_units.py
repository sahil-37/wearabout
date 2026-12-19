"""Fast unit tests: catalog, detector post-processing, metrics, drift, gate."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from wearabout.catalog import CATEGORIES, build_local, build_public, manifest_hash, split_of
from wearabout.config import ROOT, Settings
from wearabout.detector import decode, letterbox, nms
from wearabout.training.data import build_label_space, label_index
from wearabout.training.evaluate import feedback_pair_accuracy, retrieval_metrics
from wearabout.training.pipeline import gate
from wearabout.triggers import psi


# ---- catalog -----------------------------------------------------------------
def test_split_is_deterministic_and_roughly_80_10_10():
    ids = [str(i) for i in range(5000)]
    splits = pd.Series([split_of(i) for i in ids])
    assert [split_of(i) for i in ids[:50]] == list(splits[:50])
    share = splits.value_counts(normalize=True)
    assert 0.77 < share["train"] < 0.83 and 0.08 < share["test"] < 0.12


def test_manifest_hash_ignores_row_order():
    df = pd.DataFrame({"item_id": ["1", "2"], "category": ["topwear", "footwear"], "article_type": ["a", "b"],
                       "colour": ["Red", "Blue"], "gender": ["men", "women"]})
    assert manifest_hash(df) == manifest_hash(df.iloc[::-1])
    assert manifest_hash(df) != manifest_hash(df.assign(colour=["Red", "Red"]))


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (60, 80), (10, 20, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def test_build_public_maps_subcategories(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [("Topwear", "Tshirts"), ("Shoes", "Casual Shoes"), ("Flip Flops", "Flip Flops"),
            ("Bags", "Handbags"), ("Watches", "Watches"), ("Eyewear", "Sunglasses"), ("Bottomwear", "Jeans")]
    table = pa.table({
        "id": list(range(len(rows))), "gender": ["Men", "Women", "Boys", "Unisex", "Men", "Girls", "Women"],
        "subCategory": [r[0] for r in rows], "articleType": [r[1] for r in rows],
        "baseColour": ["Red"] * len(rows), "productDisplayName": [f"Item {i}" for i in range(len(rows))],
        "image": [{"bytes": _jpeg(), "path": None} for _ in rows],
    })
    pq.write_table(table, tmp_path / "shard.parquet")
    df = build_public([tmp_path / "shard.parquet"], tmp_path / "out", per_category=10)
    assert len(df) == 6  # watches dropped
    assert set(df.category) == set(CATEGORIES)
    assert df.set_index("item_id").loc["2", "category"] == "footwear"
    assert df.set_index("item_id").loc["2", "gender"] == "boys"
    assert all((tmp_path / "out" / p).exists() for p in df.image)
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["n_items"] == 6


def test_build_local_reads_original_scraper_layout(tmp_path):
    src = tmp_path / "Product"
    (src / "topwear").mkdir(parents=True)
    (src / "topwear" / "Men Black &amp_ Grey Shirt.jpg").write_bytes(_jpeg())
    (src / "metadata.json").write_text(json.dumps({
        "link": ["https://www.myntra.com/shirts/x/y/1376577/buy", "https://www.myntra.com/z/999/buy"],
        "title": ["Roadster", "Missing"], "name": ["Men Black &amp; Grey Shirt", "No Image Here"],
        "price": [629.0, 100.0], "category": ["topwear", "topwear"], "sex": ["Men", "Women"],
    }))
    df = build_local(src, tmp_path / "out")
    assert len(df) == 1
    row = df.iloc[0]
    assert row.item_id == "m1376577" and row["name"] == "Men Black & Grey Shirt"
    assert row.brand == "Roadster" and row.price == 629.0 and row.split == "gallery"


# ---- detector post-processing ------------------------------------------------
def test_letterbox_keeps_aspect_ratio():
    arr, r, (left, top) = letterbox(Image.new("RGB", (320, 640)), 640)
    assert arr.shape == (1, 3, 640, 640) and r == 1.0
    assert (left, top) == (160, 0)


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert sorted(nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)) == [0, 2]


def test_decode_maps_boxes_back_to_original_pixels():
    out = np.zeros((1, 3, 10), np.float32)
    # one confident topwear box centred at (320, 320) in letterboxed space, 100x200
    out[0, 0, :5] = [320, 320, 100, 200, 0.9]
    out[0, 0, 5] = 0.95
    out[0, 1, :5] = [100, 100, 10, 10, 0.1]  # below threshold
    dets = decode(out, conf=0.35, iou=0.45, ratio=0.5, pad=(160, 0), orig_size=(640, 1280))
    assert len(dets) == 1 and dets[0].category == "topwear"
    assert dets[0].box == pytest.approx([220, 440, 420, 840])


def test_real_detector_finds_garments_in_a_photo_or_skips():
    path = ROOT / "models" / "detector" / "best.onnx"
    if not path.exists():
        pytest.skip("detector weights not present")
    from wearabout.detector import Detector

    d = Detector(path)
    assert d(Image.new("RGB", (480, 640), (255, 255, 255))) == []  # nothing on a blank image


# ---- metrics, drift, gate ----------------------------------------------------
def test_retrieval_metrics_perfect_and_random():
    labels = [("Tshirts", "Red"), ("Tshirts", "Blue"), ("Jeans", "Blue")] * 20
    df = pd.DataFrame({"article_type": [a for a, _ in labels], "colour": [c for _, c in labels],
                       "category": ["topwear" if a == "Tshirts" else "bottomwear" for a, _ in labels],
                       "split": ["test" if i % 4 == 0 else "train" for i in range(len(labels))]})
    onehot = np.eye(3, dtype=np.float32)[[i % 3 for i in range(len(labels))]]
    perfect = retrieval_metrics(onehot + 1e-3 * np.random.default_rng(0).normal(size=onehot.shape), df)
    assert perfect["map_at_10"] == pytest.approx(1.0) and perfect["recall_at_1"] == 1.0
    rnd = np.random.default_rng(0).normal(size=(len(labels), 16)).astype(np.float32)
    assert retrieval_metrics(rnd, df)["map_at_10"] < 0.7


def test_feedback_pair_accuracy():
    q = {("r", 0): np.array([1.0, 0.0])}
    items = {"good": np.array([0.9, 0.1]), "bad": np.array([0.0, 1.0])}
    fb = [{"request_id": "r", "det_idx": 0, "item_id": "good", "label": 1},
          {"request_id": "r", "det_idx": 0, "item_id": "bad", "label": -1}]
    assert feedback_pair_accuracy(q, items, fb) == (1.0, 1)


def test_psi_zero_for_identical_and_large_for_shifted():
    a = np.array([10, 20, 30, 40])
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, a[::-1]) > 0.25


def _m(map10, per_cat=None, fb=None):
    return {"map_at_10": map10, "per_category_map_at_10": per_cat or {"topwear": map10}, "feedback_pair_acc": fb}


def test_gate_rules():
    s = Settings()
    assert gate(_m(0.3), None, s)["passed"]
    assert gate(_m(0.32), _m(0.30), s)["passed"]
    assert not gate(_m(0.30), _m(0.30), s)["passed"]  # no gain
    assert gate(_m(0.30, fb=0.80), _m(0.30, fb=0.70), s)["passed"]  # feedback gain counts
    assert not gate(_m(0.33, fb=0.60), _m(0.30, fb=0.70), s)["passed"]  # users like it less
    assert not gate(_m(0.25), _m(0.30), s)["passed"]  # worse
    regress = _m(0.33, {"topwear": 0.40, "eyewear": 0.20})
    assert not gate(regress, _m(0.30, {"topwear": 0.30, "eyewear": 0.30}), s)["passed"]
    assert gate(_m(0.30), _m(0.30), s, require_gain=False)["passed"]  # reindex


def test_label_space_falls_back_to_article_type():
    df = pd.DataFrame({"article_type": ["Tshirts"] * 6 + ["Clutches"], "colour": ["Red"] * 6 + ["Gold"],
                       "category": ["topwear"] * 6 + ["handbag"]})
    classes, cat = build_label_space(df)
    assert "Tshirts|Red" in classes and "Clutches|Gold" not in classes
    assert label_index(classes, "Clutches", "Gold") == classes.index("Clutches|*")
    assert cat["Clutches|*"] == "handbag"
