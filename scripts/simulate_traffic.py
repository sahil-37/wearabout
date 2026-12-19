"""Send realistic traffic + feedback to a running API, to exercise the MLOps loop.

Queries are catalog images from the *validation* split (never used for training
or for the test metrics), distorted to look like user photos: off-centre crops,
coloured backgrounds, slight rotation and blur. A simulated shopper rates a few
results per query: thumbs up when the result has the same article type and
colour as the query item, thumbs down otherwise.

    python -m scripts.simulate_traffic --n 200                 # traffic + feedback
    python -m scripts.simulate_traffic --n 150 --drift          # dim, desaturated photos (drift)
    python -m scripts.simulate_traffic --photos ~/outfits --n 50 --mode outfit   # your own photos
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import requests
from PIL import Image, ImageEnhance, ImageFilter

from wearabout.catalog import load_catalog
from wearabout.config import get_settings


def userify(img: Image.Image, rng: random.Random, drift: bool) -> Image.Image:
    w, h = img.size
    s = rng.uniform(0.75, 1.0)
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch))
    bg = tuple(rng.randint(150, 255) for _ in range(3))
    side = int(max(img.size) * rng.uniform(1.05, 1.3))
    canvas = Image.new("RGB", (side, side), bg)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    img = canvas.rotate(rng.uniform(-8, 8), fillcolor=bg).resize((side * 3, side * 3), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    if drift:  # night-time, washed-out phone photos
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.35, 0.55))
        img = ImageEnhance.Color(img).enhance(0.2)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--rate", type=int, default=4, help="results rated per query")
    ap.add_argument("--mode", choices=["similar", "outfit"], default="similar")
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--photos", help="folder of your own photos (no feedback is sent for these)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    endpoint = f"{args.api}/api/v1/{'find-similar' if args.mode == 'similar' else 'recommend'}"

    if args.photos:
        files = sorted(p for p in Path(args.photos).expanduser().rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        queries = [(str(p), None) for p in files]
    else:
        cat = load_catalog(get_settings().public_dir)
        val = cat[cat.split == "val"]
        queries = list(zip(val.image_path, zip(val.article_type, val.colour)))
    labels = {}
    if not args.photos:
        labels = {r.item_id: (r.article_type, r.colour) for r in load_catalog(get_settings().public_dir).itertuples()}

    up = down = errors = 0
    for i in range(args.n):
        path, truth = rng.choice(queries)
        img = Image.open(path).convert("RGB")
        if not args.photos:
            img = userify(img, rng, args.drift)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        r = requests.post(endpoint, files={"file": ("q.jpg", buf.getvalue(), "image/jpeg")},
                          data={"gender": "all", "top_k": 12}, timeout=30)
        if r.status_code != 200:
            errors += 1
            continue
        res = r.json()
        if truth is None:
            continue
        for item in res["items"][:1]:
            shown = item["results"]
            for hit in shown[:args.rate]:  # shoppers rate what they see first
                label = 1 if labels.get(hit["item_id"]) == truth else -1
                fb = requests.post(f"{args.api}/api/v1/feedback", timeout=10, json={
                    "request_id": res["request_id"], "det_idx": item["det_idx"],
                    "item_id": hit["item_id"], "label": label})
                if fb.ok:
                    up += label > 0
                    down += label < 0
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{args.n} requests, feedback +{up} / -{down}, errors {errors}")
    print(f"done: {args.n} requests, feedback +{up} / -{down}, errors {errors}")


if __name__ == "__main__":
    main()
