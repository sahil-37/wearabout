"""Serving pipeline: detect -> crop -> embed -> search, with hot model reload.

The API holds one :class:`Recommender`. A background thread polls the MLflow
registry; when the ``champion`` alias moves (promotion or rollback) the new
bundle is downloaded and loaded next to the old one, then swapped in under a
lock, so requests never see a half-loaded model.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from wearabout.catalog import CATEGORIES, GENDER_FILTER, catalog_dir, load_catalog
from wearabout.config import Settings
from wearabout.db import Store
from wearabout.detector import Detector
from wearabout.preprocess import crop, open_image, to_array
from wearabout.registry import CHAMPION, Registry

log = logging.getLogger("wearabout.service")
MAX_QUERIES = 6


class ModelNotReady(RuntimeError):
    pass


@dataclass
class Bundle:
    version: str
    config: dict
    session: object
    catalog: pd.DataFrame  # served catalog rows, aligned with ``emb``
    emb: np.ndarray
    index: dict  # category -> (FlatIndex, row positions)
    loaded_at: float

    @property
    def size(self) -> int:
        return int(self.config["img_size"])

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        x = np.stack([to_array(im, self.size) for im in images])
        return self.session.run(None, {"images": x})[0]


class FlatIndex:
    """Exact inner-product search (cosine, since embeddings are unit-norm).

    Brute force is the right tool at catalog sizes of up to a few hundred
    thousand vectors: one matrix-vector product, ~1 ms for 10k x 128.
    """

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = q.astype(np.float32) @ self.vectors.T  # (n_queries, n_items)
        k = min(k, sims.shape[1])
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(sims, top, 1).argsort(1)[:, ::-1]
        top = np.take_along_axis(top, order, 1)
        return np.take_along_axis(sims, top, 1), top


def build_index(emb: np.ndarray, catalog: pd.DataFrame) -> dict:
    """One index per category (search stays inside the detected category) plus '*'."""
    index = {}
    for c in CATEGORIES + ["*"]:
        rows = np.arange(len(catalog)) if c == "*" else np.where(catalog.category.to_numpy() == c)[0]
        if len(rows):
            index[c] = (FlatIndex(emb[rows]), rows)
    return index


def load_bundle(path: Path, version: str, settings: Settings) -> Bundle:
    import onnxruntime as ort

    cfg = json.loads((path / "config.json").read_text())
    src = settings.catalog_source
    if not (path / f"embeddings_{src}.npy").exists():
        raise ModelNotReady(f"model v{version} has no embeddings for the '{src}' catalog yet (reindex pending)")
    emb = np.load(path / f"embeddings_{src}.npy")
    ids = json.loads((path / f"ids_{src}.json").read_text())
    cat = load_catalog(catalog_dir(settings, src)).set_index("item_id")
    present = [i for i in ids if i in cat.index]
    keep = np.array([i in cat.index for i in ids])
    catalog = cat.loc[present].reset_index()
    emb = np.ascontiguousarray(emb[keep], dtype=np.float32)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path / "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
    return Bundle(version, cfg, session, catalog, emb, build_index(emb, catalog), time.time())


class Recommender:
    def __init__(self, settings: Settings, store: Store, registry: Registry):
        self.s, self.store, self.registry = settings, store, registry
        self.bundle: Bundle | None = None
        self.detector: Detector | None = None
        self.detector_error: str | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._images: dict[str, str] = {}
        self._build_image_map()
        try:
            self.detector = Detector(settings.detector_path, settings.det_conf, settings.det_iou)
        except Exception as e:  # served without detection rather than with fake boxes
            self.detector_error = str(e)
            log.error("detector unavailable: %s", e)

    # ---- model lifecycle ----------------------------------------------------
    def refresh(self, force: bool = False) -> bool:
        """Load the champion if it changed. Returns True when a new model was swapped in."""
        try:
            version = self.registry.alias_version(CHAMPION)
            if not version:
                self.last_error = "no champion model registered yet (the worker bootstraps one)"
                return False
            if self.bundle and self.bundle.version == version and not force:
                return False
            new = load_bundle(self.registry.download(version), version, self.s)
        except ModelNotReady as e:
            self.last_error = str(e)
            return False
        except Exception as e:
            self.last_error = f"reload failed: {e}"
            log.exception("model reload failed")
            return False
        with self._lock:
            old, self.bundle = self.bundle, new
        self.last_error = None
        self._build_image_map()
        self.store.event("reload", {"version": version, "previous": old.version if old else None})
        log.info("serving model v%s (%d catalog items)", version, len(new.catalog))
        return True

    def start_reloader(self, on_reload=None) -> None:
        def loop():
            while not self._stop.wait(self.s.reload_seconds):
                if self.refresh() and on_reload:
                    on_reload()

        threading.Thread(target=loop, daemon=True, name="model-reloader").start()

    def stop(self) -> None:
        self._stop.set()

    # ---- inference ------------------------------------------------------------
    def _search(self, b: Bundle, q: np.ndarray, category: str, gender: str, top_k: int) -> list[dict]:
        ix, rows = b.index.get(category) or b.index["*"]
        allowed = GENDER_FILTER.get(gender)
        k = min(len(rows), top_k * 8 if allowed else top_k)
        sims, pos = ix.search(q[None], k)
        out = []
        for sim, p in zip(sims[0], pos[0]):
            item = b.catalog.iloc[rows[p]]
            if allowed and item.gender not in allowed:
                continue
            out.append(self._item(item, float(sim)))
            if len(out) == top_k:
                break
        return out

    @staticmethod
    def _item(r: pd.Series, sim: float) -> dict:
        price = r.price if isinstance(r.price, (int, float)) and not np.isnan(r.price) else None
        return {
            "item_id": r.item_id, "name": r["name"], "brand": r.brand or None, "category": r.category,
            "article_type": r.article_type or None, "colour": r.colour or None, "gender": r.gender,
            "price": price, "product_url": r.product_url or None,
            "image_url": f"/api/v1/items/{r.item_id}/image", "similarity": round(sim, 4),
        }

    def _guess_category(self, b: Bundle, q: np.ndarray) -> tuple[str, float]:
        """Category of an un-detected image by vote of its 15 nearest catalog items."""
        ix, rows = b.index["*"]
        _, pos = ix.search(q[None], 15)
        cats = b.catalog.category.to_numpy()[rows[pos[0]]]
        values, counts = np.unique(cats, return_counts=True)
        return str(values[counts.argmax()]), float(counts.max() / counts.sum())

    def recommend(self, data: bytes, mode: str = "outfit", gender: str = "all", top_k: int = 8,
                  endpoint: str = "recommend") -> dict:
        b = self.bundle
        if b is None:
            raise ModelNotReady(self.last_error or "model is loading")
        rid = uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        stages: dict[str, float] = {}

        def tick(name: str, since: float) -> float:
            now = time.perf_counter()
            stages[name] = round((now - since) * 1000, 1)
            return now

        img = open_image(data)
        t = tick("decode", t0)
        queries: list[dict] = []
        if mode == "outfit":
            if self.detector is None:
                raise ModelNotReady(f"detector unavailable: {self.detector_error}")
            dets = self.detector(img)[:MAX_QUERIES]
            t = tick("detect", t)
            queries = [{"category": d.category, "confidence": round(d.confidence, 3), "box": d.box,
                        "source": "detector", "image": crop(img, d.box)} for d in dets]
        if not queries:  # find-similar mode, or nothing detected: use the whole image
            queries = [{"category": None, "confidence": None, "box": [0, 0, img.width, img.height],
                        "source": "whole_image", "image": img}]
        embs = b.embed([q["image"] for q in queries])
        t = tick("embed", t)

        out = []
        for i, (q, e) in enumerate(zip(queries, embs)):
            if q["category"] is None:
                q["category"], q["confidence"] = self._guess_category(b, e)
            results = self._search(b, e, q["category"], gender, top_k)
            q["results"] = results
            q["top1"] = results[0]["similarity"] if results else None
            out.append(q)
        t = tick("search", t)

        if self.s.store_queries:
            qdir = self.s.queries_dir / rid
            qdir.mkdir(parents=True, exist_ok=True)
        for i, q in enumerate(out):
            path = ""
            if self.s.store_queries:
                path = str(qdir / f"{i}.jpg")
                q["image"].convert("RGB").save(path, quality=90)
            self.store.log_query(rid, i, q["category"], q["confidence"] or 0.0, q["source"], path,
                                 q["top1"] or 0.0, [r["item_id"] for r in q["results"]])
        stages["store"] = round((time.perf_counter() - t) * 1000, 1)
        latency = round((time.perf_counter() - t0) * 1000, 1)

        top1s = [q["top1"] for q in out if q["top1"] is not None]
        self.store.log_request(id=rid, endpoint=endpoint, model_version=b.version, catalog=self.s.catalog_source,
                               status="ok", latency_ms=latency, stage_ms=stages, n_queries=len(out),
                               categories=[q["category"] for q in out],
                               top1=float(np.mean(top1s)) if top1s else None)
        W, H = img.size
        return {
            "request_id": rid, "model_version": b.version, "catalog": self.s.catalog_source, "mode": mode,
            "latency_ms": latency, "stages_ms": stages, "image": {"width": W, "height": H},
            "items": [{
                "det_idx": i, "category": q["category"], "confidence": q["confidence"], "source": q["source"],
                "box": [round(q["box"][0] / W, 4), round(q["box"][1] / H, 4),
                        round(q["box"][2] / W, 4), round(q["box"][3] / H, 4)],
                "results": q["results"],
            } for i, q in enumerate(out)],
        }

    def _build_image_map(self) -> None:
        paths: dict[str, str] = {}
        for src in ("local", "public"):
            try:
                df = load_catalog(catalog_dir(self.s, src))
            except FileNotFoundError:
                continue
            paths.update(zip(df.item_id, df.image_path))
        self._images = paths

    def item_image(self, item_id: str) -> Path | None:
        """Image path for a catalog id (ids only: no client-supplied paths)."""
        p = self._images.get(item_id)
        return Path(p) if p else None
