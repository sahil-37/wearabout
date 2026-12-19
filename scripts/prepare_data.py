"""Build the catalog(s) the app serves and trains on.

    python -m scripts.prepare_data                  # public catalog (default)
    python -m scripts.prepare_data --source local --local-dir "/path/to/Product"

The public catalog is always needed: the encoder is trained and evaluated on
its labels, whichever catalog is served.
"""
from __future__ import annotations

import argparse
import json
import time

from wearabout.catalog import build_local, build_public_catalog
from wearabout.config import get_settings


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["public", "local"], default="public")
    ap.add_argument("--per-category", type=int, default=s.per_category)
    ap.add_argument("--local-dir", default=str(s.local_catalog_dir or ""))
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep the ~270 MB source download in data/raw (default: temp dir, deleted after)")
    args = ap.parse_args()

    t0 = time.time()
    if args.source == "public":
        out = s.public_dir
        out.mkdir(parents=True, exist_ok=True)
        print("downloading the public dataset (~270 MB, only the sampled 30 MB of photos are kept)...")
        df = build_public_catalog(s, per_category=args.per_category, keep_raw=args.keep_raw)
    else:
        if not args.local_dir:
            raise SystemExit("--local-dir (or LOCAL_CATALOG_DIR) must point at your catalog folder")
        from pathlib import Path
        out = s.local_dir
        out.mkdir(parents=True, exist_ok=True)
        df = build_local(Path(args.local_dir).expanduser(), out)
    manifest = json.loads((out / "manifest.json").read_text())
    print(f"wrote {len(df)} items to {out} in {time.time() - t0:.0f}s")
    print(json.dumps({k: manifest[k] for k in ("hash", "categories", "splits")}, indent=2))


if __name__ == "__main__":
    main()
