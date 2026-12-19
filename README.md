# Wearabout

**Shop the look from a photo.** Upload an outfit picture; Wearabout finds every
garment in it (YOLOv5), embeds each crop with a fine-tuned image encoder and
returns the most similar products from a catalog. Every thumbs up / thumbs
down a shopper gives is logged, and a training worker retrains the encoder when
enough feedback arrives, when the incoming photos drift, on a schedule, or on
demand. New models are evaluated, gated against the current champion in an
MLflow model registry and hot-swapped into the API with no restart.

The whole system runs natively from one command (no Docker needed) and
rebuilds itself from public data:

```bash
make setup && make stack
```

| | |
|---|---|
| ![User app](docs/images/find-similar.png) | ![Developer dashboard](docs/images/dashboard.png) |
| **User app**: results per detected garment, similarity score, 👍/👎 | **Developer dashboard**: triggers, jobs, registry, serving, drift |

---

## What is in the box

| Piece | What it does | Where |
|---|---|---|
| **User app** | Upload, *Full outfit* (detect every garment) or *Find similar* (whole photo), gender filter, boxes drawn on the photo, 👍/👎 per result | `frontend/src/App.jsx` |
| **Serving API** | FastAPI. Letterboxed YOLOv5 ONNX detector → crops → encoder (ONNX Runtime) → exact cosine search per category. Logs every request, crop and rating | `wearabout/service.py`, `wearabout/api/` |
| **Training pipeline** | PyTorch fine-tuning (proxy loss on catalog labels + feedback loss), ONNX export with a parity check, catalog re-embedding, offline evaluation | `wearabout/training/` |
| **Triggers + worker** | Feedback volume, drift (PSI), schedule, catalog change, manual. One job at a time, cooldown, live progress | `wearabout/triggers.py`, `wearabout/worker.py` |
| **Model registry** | MLflow runs + registered versions with `champion` / `challenger` / `previous` aliases; promotion gate; rollback | `wearabout/registry.py`, `wearabout/training/pipeline.py` |
| **Developer dashboard** | `/admin`: serving latency by stage, top-1 similarity, drift histograms, feedback rates, trigger state, jobs with logs and gate checks, registry with promote / rollback / retrain buttons | `frontend/src/admin/` |
| **Observability** | Prometheus `/metrics` (latency per stage, similarity, feedback, model version, jobs) + Prometheus in compose | `wearabout/api/metrics.py` |

## Architecture

```mermaid
flowchart LR
    U[Shopper<br/>React app] -- photo --> API
    subgraph API[FastAPI serving]
      D[YOLOv5 detector<br/>ONNX, letterbox] --> C[crops] --> E[encoder<br/>ONNX Runtime] --> S[exact cosine search<br/>per category]
    end
    API -- results --> U
    U -- 👍 / 👎 --> API
    API -- requests, crops, feedback --> DB[(SQLite<br/>ops store)]
    W[Training worker] -- polls triggers --> DB
    W -- train · export · evaluate --> R[(MLflow<br/>tracking + registry)]
    R -- champion alias --> API
    Dev[Developer<br/>/admin dashboard] -- metrics, jobs, promote, rollback --> API
    P[Prometheus] -- scrape /metrics --> API
```

The API never imports PyTorch: it serves the ONNX export. The worker image adds
CPU PyTorch for training. Both share the data volume and the MLflow server.

## Quick start

### Native (recommended)

```bash
make setup        # .venv (Python 3.11, ~1.5 GB, mostly PyTorch) + npm deps
make data         # build the public catalog: 30 MB of photos (the source download is temporary)
make bootstrap    # baseline + first fine-tuned model (about 2 min on an Apple M2 via MPS)
make stack        # API + UI :8000, training worker, MLflow UI :5001. Ctrl-C stops all
```

| URL | |
|---|---|
| http://localhost:8000 | user app |
| http://localhost:8000/admin | developer dashboard (token = `ADMIN_TOKEN`, default `dev-admin-token`) |
| http://localhost:8000/docs | OpenAPI docs |
| http://localhost:5001 | MLflow UI (runs, metrics, registered models) |

Then exercise the loop:

```bash
make simulate         # 200 user-like queries + simulated 👍/👎 -> feedback trigger
make simulate-drift   # dim, washed-out photos -> drift trigger
```

### Docker (optional)

`docker compose up --build` runs the same services plus Prometheus (:9090),
starting from an empty volume: the worker downloads the catalog and trains
the first model. It costs ~2.6 GB of images (CPU PyTorch is most of it), so it
is meant for servers and CI. GitHub Actions builds both images on every push.
`make down` removes the containers, images and volume again.

### Disk footprint

| What | Size | Notes |
|---|---|---|
| catalog photos | 30 MB | 7,473 small JPEGs; the ~270 MB source download is deleted after sampling |
| model versions | ~70 MB each | ONNX encoder (45 MB) + fp16 warm-start weights (22 MB) + embeddings, used in place (no copies) |
| retention | ≤ 3 + aliased | older versions keep their MLflow metrics but lose their files (`KEEP_MODEL_VERSIONS`) |
| user photos | a few MB | crops are kept only if rated; unrated ones are deleted after 24 h (`QUERY_CROP_HOURS`) |
| `.venv` | ~1.5 GB | PyTorch ~600 MB |

## Data

**Public catalog (default, reproducible).** A seeded, stratified sample of the
[Fashion Product Images (small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
dataset (44k products; derived from Param Aggarwal's Kaggle dataset),
downloaded at build time and never committed. Its sub-categories map onto the
detector's five classes:

| Wearabout category | Source sub-categories | Items |
|---|---|---|
| topwear | Topwear | 1,600 |
| bottomwear | Bottomwear | 1,600 |
| footwear | Shoes, Sandal, Flip Flops | 1,600 |
| eyewear | Eyewear | 1,073 (all available) |
| handbag | Bags | 1,600 |

Each item keeps its article type (Tshirts, Jeans, Heels, …) and base colour,
which are the training labels. A hash of the item id gives a fixed
80/10/10 train / val / test split. The public data has no prices or shop links,
so the cards show colour and article type instead.

**Your own catalog (optional).** The original project used a scraped Myntra
catalog: brand, ₹ price and a "View on Myntra" link per product. It is
supported as a local, never-committed source:

```bash
python -m scripts.prepare_data --source local --local-dir "/path/to/Product"
CATALOG_SOURCE=local make api      # the catalog trigger queues a reindex job
```

The encoder is always trained and evaluated on the labelled public catalog;
the served catalog only needs images. Switching catalogs changes its hash,
which fires the *catalog* trigger: a reindex job re-embeds the new catalog with
the champion's weights and registers that as a new version.

**Detector.** `models/detector/best.onnx` is a YOLOv5 model trained on 472
hand-annotated outfit photos (five classes). It is the only model in git; every
encoder is produced by the pipeline.

## The model

* **Encoder:** ResNet-18 (ImageNet weights; `conv1`…`layer2` frozen) plus a
  linear projection to a 128-d, L2-normalised embedding at 128×128 input.
* **Catalog loss:** normalised-softmax proxy loss over fine labels
  `article type | colour` (251 classes; pairs with fewer than 5 training images
  fall back to the article type).
* **Feedback loss:** a liked (query crop, item) pair is pulled together and a
  disliked pair is pushed below cosine 0.3. A liked crop also learns the
  item's class, which adapts the model from studio shots to real user photos.
* **Augmentation:** pad-to-square on white, random resized crops, flips, small
  rotations, brightness and contrast. No hue jitter, because colour is a label.
* **Serving parity:** preprocessing lives in one module (`wearabout/preprocess.py`)
  used by training, evaluation and serving. Every export is checked against
  PyTorch (max abs diff ≤ 1e-3) or the job fails.

### Evaluation

Every test-split image queries the whole catalog (itself excluded). A result
is **relevant** when it has the same article type *and* colour. The gate metric
is **mAP@10**.

| Model | mAP@10 | Recall@1 | Recall@10 | topwear | bottomwear | footwear | eyewear | handbag |
|---|---|---|---|---|---|---|---|---|
| v1: ImageNet ResNet-18, frozen | 0.188 | 0.343 | 0.736 | 0.124 | 0.180 | 0.165 | 0.322 | 0.198 |
| v2: fine-tuned, 6 epochs | **0.319** | **0.457** | **0.785** | 0.273 | 0.293 | 0.285 | 0.394 | 0.390 |

Fine-tuning gives +70% mAP@10 over off-the-shelf features. Category precision@10
is ~0.98 for both: the base model already knows a shoe from a bag, and
fine-tuning teaches *which* shoe.

## The MLOps loop

### Triggers

| Trigger | Fires when | Job |
|---|---|---|
| feedback | new 👍/👎 since the last training ≥ `FEEDBACK_TRIGGER` (50) | train |
| drift | PSI of live top-1 similarity, or of the detected-category mix, between the first and the latest `DRIFT_WINDOW` requests served by the champion ≥ 0.25 | train |
| schedule | last successful training older than `RETRAIN_SCHEDULE_HOURS` (168) | train |
| catalog | served catalog hash ≠ the hash the champion indexed | reindex |
| manual | *Retrain now* / *Reindex catalog* on the dashboard, or `POST /api/admin/jobs` | either |

Only one job runs at a time; automatic triggers respect a cooldown. A retrain
warm-starts from the champion (2 epochs) on catalog labels plus all feedback
except a fixed 20% of requests (by id hash), which is held out to score it.

### Promotion gate

A new version is always registered and gets the `challenger` alias. It becomes
`champion` only if all checks pass (otherwise the champion stays):

1. **Non-inferior mAP@10:** no more than 0.005 below the champion.
2. **No category regression:** no category's mAP@10 drops by more than 0.03.
3. **Non-inferior feedback accuracy:** on held-out feedback (pairs of liked vs
   disliked results for the same photo), no more than 5 points worse.
4. **Measurable gain:** mAP@10 +0.002, or held-out feedback accuracy +2 points.

The old champion becomes `previous`. *Roll back* swaps them back. The API polls
the registry every 10 s and loads a new champion next to the old one before
swapping, so requests never see a half-loaded model.

### A run of the loop (from the dashboard above)

| Job | Trigger | Candidate vs champion | Decision |
|---|---|---|---|
| 1 | bootstrap | ImageNet baseline, mAP@10 0.188 | promoted (first model) |
| 2 | bootstrap | 0.319 vs 0.188 | promoted |
| 3 | feedback (600 ratings) | mAP@10 0.3185 vs 0.3190; feedback acc 0.805 vs 0.792 (+1.3 pts) | **rejected**: no measurable gain |
| 4 | feedback (1,200 ratings) | mAP@10 0.327 vs 0.319 | promoted |
| 5 | drift (PSI 0.71 on dim, washed-out photos) | mAP@10 0.339 vs 0.327; feedback acc 0.817 vs 0.748 | promoted |

The feedback here comes from `scripts/simulate_traffic.py`. Validation-split
images, never trained or tested on, are distorted to look like user photos, and
a simulated shopper likes a result only when its article type and colour match.
Held-out feedback sets are small (~100 pairs), so that metric moves by several
points from run to run. That is why the gate uses tolerances, not raw
comparisons.

## Developer API

All `/api/admin/*` routes need the `X-Admin-Token` header.

| Method | Path | |
|---|---|---|
| POST | `/api/v1/recommend` | multipart `file`, `gender` (all/men/women), `top_k`: detect + search per garment |
| POST | `/api/v1/find-similar` | same, whole photo |
| POST | `/api/v1/feedback` | `{request_id, det_idx, item_id, label: 1 \| -1}`; only items that were shown |
| GET | `/api/v1/items/{id}/image` | catalog image by id (no client-supplied paths) |
| GET | `/api/health`, `/metrics` | health, Prometheus |
| GET | `/api/admin/overview` · `/serving?hours=` · `/triggers` · `/feedback` · `/events` | dashboard data |
| GET/POST | `/api/admin/jobs` · `/jobs/{id}` · `/jobs/{id}/cancel` | queue, inspect (live log), cancel |
| GET/POST | `/api/admin/models` · `/models/{v}/promote` · `/rollback` · `/reload` | registry |

Prometheus series: `wearabout_requests_total`, `wearabout_request_latency_seconds`,
`wearabout_stage_latency_seconds{stage=decode|detect|embed|search|store}`,
`wearabout_top1_similarity`, `wearabout_queries_per_request`,
`wearabout_feedback_total`, `wearabout_model_version`,
`wearabout_model_reloads_total`, `wearabout_jobs`.

Typical latency on an M2 CPU: ~130 ms for a full outfit with 4-5 garments
(detector ~70 ms, encoder ~35 ms for all crops, search ~3 ms), ~40 ms for
*Find similar*.

## Configuration

See [.env.example](.env.example). The main knobs are `CATALOG_SOURCE`,
`BACKBONE` (`resnet18` | `mobilenet_v3_small`), `EPOCHS` / `FINETUNE_EPOCHS`,
the trigger thresholds, the gate tolerances, `AUTO_PROMOTE` (set `false` to
promote by hand from the dashboard) and `ADMIN_TOKEN`.

## Tests and CI

```bash
make test      # 21 tests, ~10 s on CPU
```

`tests/test_end_to_end.py` runs the full loop on a tiny synthetic catalog:
bootstrap → serve → feedback (with validation) → feedback trigger → retrain →
gate → promotion → hot reload → rollback → catalog-change reindex, plus model
retention and the clean-up of unrated user photos. It also covers the admin
auth and the image endpoint's refusal of traversal attempts.
`tests/test_units.py` covers the catalog adapters, letterbox/NMS/decoding,
metrics, PSI and the gate rules. GitHub Actions runs the tests, lints and
builds the UI, and builds both Docker images.

## Layout

```
wearabout/
  config.py         settings from env
  catalog.py        public + local catalog adapters, split, manifest hash
  preprocess.py     shared image preprocessing (train = serve)
  detector.py       YOLOv5 ONNX: letterbox, decode, NMS
  service.py        serving pipeline + hot reload
  registry.py       MLflow registry helpers (aliases, bundles)
  triggers.py       trigger evaluation, PSI drift
  worker.py         job runner
  db.py             SQLite ops store
  api/              FastAPI app, admin router, Prometheus metrics
  training/         model, datasets, train loop, evaluation, pipeline
frontend/src/       user app (App.jsx) and developer dashboard (admin/)
scripts/            prepare_data.py, simulate_traffic.py
models/detector/    YOLOv5 weights (ONNX) + class names
deploy/             Prometheus config
```

## Limitations

* The public catalog images are small (60×80), so product cards look soft. The
  local catalog has full-size images.
* The detector saw 472 photos, with few eyewear and handbag boxes. It misses
  small accessories more often than garments. Retraining it is outside the
  automated loop.
* Ratings in the demo are simulated. With real users the same code path
  applies, but feedback is noisier and the 20% held-out set needs more volume.
* SQLite and one worker suit a single-node deployment. A larger setup would
  move the ops store to Postgres and the job queue to a real broker.
* The user API has no authentication or rate limiting.

## Credits

* Product images and labels: Fashion Product Images (small) on Hugging Face,
  derived from Param Aggarwal's Kaggle dataset. Downloaded at run time, not
  redistributed here.
* Detector trained with [YOLOv5](https://github.com/ultralytics/yolov5)
  (AGPL-3.0).
