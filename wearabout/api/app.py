"""FastAPI application: user API, developer (admin) API, metrics, static UI.

    uvicorn --factory wearabout.api.app:create_app --port 8000
"""
from __future__ import annotations

import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from wearabout.api import admin, metrics
from wearabout.config import ROOT, Settings, get_settings
from wearabout.db import Store
from wearabout.registry import Registry
from wearabout.service import ModelNotReady, Recommender

log = logging.getLogger("wearabout.api")
DIST = ROOT / "frontend" / "dist"


class FeedbackIn(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    det_idx: int = Field(ge=0, le=20)
    item_id: str = Field(min_length=1, max_length=64)
    label: Literal[1, -1]


def create_app(settings: Settings | None = None, start_reloader: bool = True) -> FastAPI:
    s = settings or get_settings()
    s.ensure_dirs()
    store = Store(s.db_path)
    registry = Registry(s.tracking_uri, s.model_name, s.model_cache)
    rec = Recommender(s, store, registry)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if rec.refresh():
            metrics.RELOADS.inc()
        if start_reloader:
            rec.start_reloader(on_reload=metrics.RELOADS.inc)
        yield
        rec.stop()

    app = FastAPI(title="Wearabout API", version="2.0.0", lifespan=lifespan,
                  description="Shop-the-look: garment detection + learned visual similarity search.")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.state.settings, app.state.store, app.state.registry, app.state.rec = s, store, registry, rec

    def require_admin(x_admin_token: str = Header(default="")) -> None:
        if not secrets.compare_digest(x_admin_token, s.admin_token):
            raise HTTPException(401, "missing or wrong X-Admin-Token")

    # ---- user API -------------------------------------------------------------
    @app.get("/api/health")
    def health():
        b = rec.bundle
        return {"status": "ok" if b else "loading", "model_version": b.version if b else None,
                "catalog": s.catalog_source, "detector": rec.detector is not None, "detail": rec.last_error}

    async def _run(file: UploadFile, mode: str, gender: str, top_k: int, endpoint: str):
        data = await file.read()
        if len(data) > s.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"image larger than {s.max_upload_mb:g} MB")
        try:
            result = await run_in_threadpool(rec.recommend, data, mode, gender, top_k, endpoint)
        except (UnidentifiedImageError, OSError):
            metrics.REQUESTS.labels(endpoint, "bad_image").inc()
            raise HTTPException(400, "could not read that file as an image")
        except ModelNotReady as e:
            metrics.REQUESTS.labels(endpoint, "unavailable").inc()
            raise HTTPException(503, str(e))
        except Exception as e:
            metrics.REQUESTS.labels(endpoint, "error").inc()
            store.log_request(id=uuid.uuid4().hex[:16], endpoint=endpoint, status="error", error=str(e)[:500],
                              model_version=rec.bundle.version if rec.bundle else None, catalog=s.catalog_source)
            log.exception("recommendation failed")
            raise HTTPException(500, "recommendation failed")
        metrics.observe(result, endpoint)
        return result

    @app.post("/api/v1/recommend")
    async def recommend(file: UploadFile = File(...), gender: str = Form("all"),
                        top_k: int = Form(8, ge=1, le=24)):
        """Full outfit: detect every garment and find similar products for each."""
        return await _run(file, "outfit", gender, top_k, "recommend")

    @app.post("/api/v1/find-similar")
    async def find_similar(file: UploadFile = File(...), gender: str = Form("all"),
                           top_k: int = Form(12, ge=1, le=48)):
        """Single product: embed the whole image and search its category."""
        return await _run(file, "similar", gender, top_k, "find-similar")

    @app.post("/api/v1/feedback")
    def feedback(body: FeedbackIn):
        q = store.get_query(body.request_id, body.det_idx)
        if not q:
            raise HTTPException(404, "unknown request_id/det_idx")
        if body.item_id not in (q["result_ids"] or []):
            raise HTTPException(400, "item was not among the results shown for this query")
        version = store.query("SELECT model_version FROM requests WHERE id=?", (body.request_id,))
        store.add_feedback(body.request_id, body.det_idx, body.item_id, body.label,
                           version[0]["model_version"] if version else None, q["category"])
        metrics.FEEDBACK.labels("up" if body.label > 0 else "down").inc()
        return {"ok": True}

    @app.get("/api/v1/items/{item_id}/image")
    def item_image(item_id: str):
        path = rec.item_image(item_id)
        if path is None or not path.exists():
            raise HTTPException(404, "unknown item")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    # ---- developer API ----------------------------------------------------------
    app.include_router(admin.router(s, store, registry, rec), prefix="/api/admin",
                       dependencies=[Depends(require_admin)])

    @app.get("/metrics", include_in_schema=False)
    def prom():
        b = rec.bundle
        if b:
            metrics.MODEL_INFO.set(float(b.version))
        for row in store.query("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"):
            metrics.JOBS.labels(row["status"]).set(row["n"])
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(HTTPException)
    async def http_error(_, exc: HTTPException):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    # ---- built frontend (user app at /, developer dashboard at /admin) ----------
    if DIST.exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith(("api/", "metrics")):
                raise HTTPException(404, "not found")
            f = (DIST / path).resolve()
            if path and f.is_file() and DIST.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(DIST / "index.html")

    app.state.started = time.time()
    return app

