"""Product catalogs: one schema, two sources.

Every catalog is a folder holding ``catalog.csv``, ``manifest.json`` and an
``images/`` directory, with these columns:

    item_id, name, brand, category, article_type, colour, gender,
    price, product_url, image, split

``category`` is always one of the five classes the detector predicts
(topwear, bottomwear, footwear, eyewear, handbag), so the detector, the
encoder and the index all speak the same labels.

* ``public``: a seeded, stratified subset of the public Fashion Product Images
  (small) dataset. It has fine labels (article type, colour) used to train and
  evaluate the encoder. It has no prices or shop links.
* ``local``: your own scraped catalog (the original Myntra folder with
  ``metadata.json`` and one sub-folder per category). It has brand, ₹ price and
  a product link, but no fine labels, so it is only served, never trained on.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CATEGORIES = ["topwear", "bottomwear", "footwear", "eyewear", "handbag"]

# public dataset subCategory -> project category
PUBLIC_SUBCATEGORY_MAP = {
    "Topwear": "topwear",
    "Bottomwear": "bottomwear",
    "Shoes": "footwear",
    "Sandal": "footwear",
    "Flip Flops": "footwear",
    "Eyewear": "eyewear",
    "Bags": "handbag",
}
PUBLIC_GENDER_MAP = {"Men": "men", "Women": "women", "Unisex": "unisex", "Boys": "boys", "Girls": "girls"}

HF_REPO = "ashraq/fashion-product-images-small"
HF_FILES = [
    "data/train-00000-of-00002-6cff4c59f91661c3.parquet",
    "data/train-00001-of-00002-bb459e5ac5f01e71.parquet",
]
COLUMNS = [
    "item_id", "name", "brand", "category", "article_type", "colour",
    "gender", "price", "product_url", "image", "split",
]

# which genders an item may have to be shown for a gender filter
GENDER_FILTER = {
    "men": {"men", "boys", "unisex", "n.a.", ""},
    "women": {"women", "girls", "unisex", "n.a.", ""},
}


def split_of(item_id: str) -> str:
    """Deterministic 80/10/10 split from a hash of the id (stable across runs)."""
    bucket = int(hashlib.md5(str(item_id).encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def manifest_hash(df: pd.DataFrame) -> str:
    cols = ["item_id", "category", "article_type", "colour", "gender"]
    payload = df[cols].astype(str).sort_values("item_id").to_csv(index=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _write(df: pd.DataFrame, out_dir: Path, source: dict) -> pd.DataFrame:
    df = df[COLUMNS].sort_values("item_id").reset_index(drop=True)
    df.to_csv(out_dir / "catalog.csv", index=False)
    manifest = {
        "source": source,
        "n_items": int(len(df)),
        "hash": manifest_hash(df),
        "categories": {c: int((df.category == c).sum()) for c in CATEGORIES},
        "splits": df.split.value_counts().to_dict(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return df


# --------------------------------------------------------------------------
# public source
# --------------------------------------------------------------------------
def download_public(raw_dir: Path) -> list[Path]:
    """Download the two parquet shards (~270 MB) once; later calls are no-ops."""
    import requests

    dest = raw_dir / "fashion-product-images-small"
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in HF_FILES:
        p = dest / Path(f).name
        if not p.exists() or p.stat().st_size < 1_000_000:
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{f}"
            tmp = p.with_suffix(".part")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.rename(p)
        paths.append(p)
    return paths


def build_public(parquets: list[Path], out_dir: Path, per_category: int = 1600, seed: int = 0) -> pd.DataFrame:
    """Sample ``per_category`` items per project category and write the catalog."""
    import pyarrow.parquet as pq

    meta = pd.concat(
        [pq.read_table(p, columns=["id", "gender", "subCategory", "articleType", "baseColour",
                                   "productDisplayName"]).to_pandas() for p in parquets],
        ignore_index=True,
    )
    meta["shard"] = np.concatenate([np.full(pq.ParquetFile(p).metadata.num_rows, i) for i, p in enumerate(parquets)])
    meta["row"] = np.concatenate([np.arange(pq.ParquetFile(p).metadata.num_rows) for p in parquets])
    meta["category"] = meta.subCategory.map(PUBLIC_SUBCATEGORY_MAP)
    meta = meta.dropna(subset=["category", "articleType", "baseColour", "productDisplayName"])
    meta = meta.drop_duplicates("id")

    rng = np.random.default_rng(seed)
    picked = []
    for cat in CATEGORIES:
        rows = meta[meta.category == cat]
        n = min(per_category, len(rows))
        picked.append(rows.iloc[np.sort(rng.choice(len(rows), size=n, replace=False))])
    sel = pd.concat(picked)

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for shard, p in enumerate(parquets):
        wanted = sel[sel.shard == shard]
        if wanted.empty:
            continue
        table = pq.read_table(p, columns=["id", "image"]).to_pandas()
        by_row = table.iloc[wanted.row.to_numpy()]
        for item_id, img in zip(by_row.id, by_row.image):
            path = img_dir / f"{item_id}.jpg"
            if not path.exists():
                Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(path, quality=92)

    df = pd.DataFrame({
        "item_id": sel.id.astype(str),
        "name": sel.productDisplayName.str.strip(),
        "brand": "",
        "category": sel.category,
        "article_type": sel.articleType,
        "colour": sel.baseColour,
        "gender": sel.gender.map(PUBLIC_GENDER_MAP).fillna("unisex"),
        "price": np.nan,
        "product_url": "",
        "image": "images/" + sel.id.astype(str) + ".jpg",
    })
    df["split"] = df.item_id.map(split_of)
    return _write(df, out_dir, {"type": "public", "dataset": HF_REPO, "per_category": per_category, "seed": seed})


def build_public_catalog(settings, per_category: int = 1600, keep_raw: bool = False) -> pd.DataFrame:
    """Download, sample and write the public catalog.

    The source shards are read from ``data/raw`` if already there; otherwise
    they are downloaded to a temporary folder and deleted afterwards, so the
    project only ever keeps the sampled photos (~30 MB).
    """
    import tempfile

    out = settings.public_dir
    out.mkdir(parents=True, exist_ok=True)
    cached = settings.raw_dir / "fashion-product-images-small"
    if keep_raw or cached.exists():
        return build_public(download_public(settings.raw_dir), out, per_category=per_category)
    with tempfile.TemporaryDirectory(prefix="wearabout-raw-") as tmp:
        return build_public(download_public(Path(tmp)), out, per_category=per_category)


# --------------------------------------------------------------------------
# local source (your own catalog folder)
# --------------------------------------------------------------------------
def build_local(product_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Import a folder laid out as ``metadata.json`` + ``<category>/<name>.jpg``.

    metadata.json is a dict of parallel lists: link, title (brand), name,
    price, category, sex. Image files are named after ``name`` with ``&amp;``
    written as ``&amp_`` (how the original scraper saved them).
    """
    meta = json.loads((product_dir / "metadata.json").read_text())
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for i in range(len(meta["name"])):
        raw_name, cat = meta["name"][i], meta["category"][i].strip().lower()
        src = product_dir / cat / (raw_name.replace("&amp;", "&amp_") + ".jpg")
        if cat not in CATEGORIES or not src.exists():
            missing += 1
            continue
        link = meta["link"][i]
        m = re.search(r"/(\d+)/buy", link)
        item_id = f"m{m.group(1)}" if m else f"local{i}"
        dst = img_dir / f"{item_id}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
        rows.append({
            "item_id": item_id,
            "name": raw_name.replace("&amp;", "&").strip(),
            "brand": str(meta["title"][i]).strip(),
            "category": cat,
            "article_type": "",
            "colour": "",
            "gender": str(meta["sex"][i]).strip().lower(),
            "price": meta["price"][i],
            "product_url": link,
            "image": f"images/{item_id}.jpg",
            "split": "gallery",
        })
    df = pd.DataFrame(rows).drop_duplicates("item_id")
    return _write(df, out_dir, {"type": "local", "skipped": missing})


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def catalog_dir(settings, source: str | None = None) -> Path:
    source = source or settings.catalog_source
    if source not in {"public", "local"}:
        raise ValueError(f"CATALOG_SOURCE must be 'public' or 'local', got {source!r}")
    return settings.public_dir if source == "public" else settings.local_dir


def load_catalog(folder: Path) -> pd.DataFrame:
    """Read a catalog folder; adds an absolute ``image_path`` column."""
    csv = folder / "catalog.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"No catalog at {folder}. Run `python -m scripts.prepare_data` first."
        )
    df = pd.read_csv(csv, dtype={"item_id": str}, keep_default_na=False,
                     na_values={"price": [""]})
    df["image_path"] = df.image.map(lambda p: str(folder / p))
    return df


def load_manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text())
