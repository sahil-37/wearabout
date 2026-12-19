"""Developer API behind the dashboard at /admin (needs the X-Admin-Token header).

Read side: serving health and latency, drift, feedback, trigger state, jobs
with live logs, and the model registry. Write side: queue a training or
reindex job, cancel a job, promote a version, roll back, force a reload.
"""
from __future__ import annotations

import time
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from wearabout.catalog import CATEGORIES
from wearabout.config import Settings
from wearabout.db import Store
from wearabout.registry import CHALLENGER, CHAMPION, PREVIOUS, Registry
from wearabout.service import Recommender
from wearabout.triggers import evaluate


class JobIn(BaseModel):
    kind: Literal["train", "reindex"] = "train"
    reason: str = "requested from the dashboard"


def _pct(values, q) -> float | None:
    v = [x for x in values if x is not None]
    return round(float(np.percentile(v, q)), 1) if v else None


def router(s: Settings, store: Store, registry: Registry, rec: Recommender) -> APIRouter:
    r = APIRouter(tags=["admin"])

    @r.get("/overview")
    def overview():
        b = rec.bundle
        hb, hb_ts = store.get_kv("worker_heartbeat")
        day = time.time() - 86400
        counts = store.query(
            "SELECT COUNT(*) AS n, SUM(status='ok') AS ok, AVG(CASE WHEN status='ok' THEN latency_ms END) AS lat "
            "FROM requests WHERE ts > ?", (day,))[0]
        fb = store.query("SELECT COUNT(*) AS n, SUM(label>0) AS up FROM feedback")[0]
        return {
            "serving": {
                "version": b.version if b else None, "loaded_at": b.loaded_at if b else None,
                "kind": b.config.get("kind") if b else None, "parent": b.config.get("parent") if b else None,
                "catalog": s.catalog_source, "catalog_items": int(len(b.catalog)) if b else 0,
                "detector": rec.detector is not None, "detector_error": rec.detector_error,
                "error": rec.last_error,
            },
            "aliases": {a: registry.alias_version(a) for a in (CHAMPION, CHALLENGER, PREVIOUS)},
            "worker": {"alive": bool(hb_ts and time.time() - hb_ts < max(60, 4 * s.worker_poll_seconds)),
                       "last_seen": hb_ts},
            "active_job": store.active_job(),
            "last_24h": {"requests": counts["n"], "ok": counts["ok"] or 0,
                         "mean_latency_ms": round(counts["lat"], 1) if counts["lat"] else None},
            "feedback": {"total": fb["n"], "up": fb["up"] or 0},
            "links": {"mlflow": s.mlflow_ui_url, "prometheus": s.prometheus_ui_url, "metrics": "/metrics",
                      "api_docs": "/docs"},
            "config": {"feedback_trigger": s.feedback_trigger, "drift_psi": s.drift_psi,
                       "drift_window": s.drift_window, "schedule_hours": s.schedule_hours,
                       "cooldown_minutes": s.cooldown_minutes, "auto_promote": s.auto_promote,
                       "backbone": s.backbone, "epochs": s.epochs, "finetune_epochs": s.finetune_epochs},
        }

    @r.get("/serving")
    def serving(hours: float = Query(24, gt=0, le=24 * 30)):
        since = time.time() - hours * 3600
        rows = store.query("SELECT ts, endpoint, status, latency_ms, stage_ms, n_queries, categories, top1, "
                           "model_version FROM requests WHERE ts > ? ORDER BY ts", (since,))
        bucket = max(60, int(hours * 3600 / 48))
        series, stages = [], {}
        if rows:
            df = pd.DataFrame(rows)
            df["bucket"] = (df.ts // bucket * bucket).astype(int)
            for b, g in df.groupby("bucket"):
                ok = g[g.status == "ok"]
                series.append({"t": int(b), "requests": int(len(g)), "errors": int((g.status != "ok").sum()),
                               "p50_ms": _pct(ok.latency_ms, 50), "p95_ms": _pct(ok.latency_ms, 95),
                               "top1": round(float(ok.top1.mean()), 4) if ok.top1.notna().any() else None})
            for st in df[df.status == "ok"].stage_ms:
                for k, v in (st or {}).items():
                    stages.setdefault(k, []).append(v)
        cat_counts = dict.fromkeys(CATEGORIES, 0)
        for row in rows:
            for c in row["categories"] or []:
                cat_counts[c] = cat_counts.get(c, 0) + 1
        ok = [x for x in rows if x["status"] == "ok"]
        return {
            "hours": hours, "bucket_seconds": bucket, "series": series,
            "stages": {k: {"p50": _pct(v, 50), "p95": _pct(v, 95)} for k, v in stages.items()},
            "categories": cat_counts,
            "totals": {"requests": len(rows), "errors": len(rows) - len(ok),
                       "p50_ms": _pct([x["latency_ms"] for x in ok], 50),
                       "p95_ms": _pct([x["latency_ms"] for x in ok], 95),
                       "mean_top1": round(float(np.mean([x["top1"] for x in ok if x["top1"] is not None])), 4)
                       if any(x["top1"] is not None for x in ok) else None},
            "by_version": pd.DataFrame(ok).groupby("model_version").size().to_dict() if ok else {},
        }

    @r.get("/triggers")
    def triggers():
        return evaluate(store, registry, s)

    @r.get("/feedback")
    def feedback():
        by_cat = store.query("SELECT category, SUM(label>0) AS up, SUM(label<0) AS down FROM feedback "
                             "GROUP BY category")
        by_ver = store.query("SELECT model_version, SUM(label>0) AS up, SUM(label<0) AS down FROM feedback "
                             "GROUP BY model_version ORDER BY CAST(model_version AS INTEGER)")
        recent = store.query("SELECT id, ts, request_id, det_idx, item_id, label, model_version, category "
                             "FROM feedback ORDER BY id DESC LIMIT 15")
        return {"by_category": by_cat, "by_version": by_ver, "recent": recent}

    @r.get("/jobs")
    def jobs(limit: int = Query(30, le=200)):
        return store.jobs(limit)

    @r.get("/jobs/{job_id}")
    def job(job_id: int):
        j = store.job(job_id)
        if not j:
            raise HTTPException(404, "no such job")
        return j

    @r.post("/jobs")
    def create_job(body: JobIn):
        if (a := store.active_job()) is not None:
            raise HTTPException(409, f"job {a['id']} is already {a['status']}")
        if body.kind == "reindex" and not registry.alias_version(CHAMPION):
            raise HTTPException(409, "no champion to reindex yet")
        return store.job(store.enqueue(body.kind, "manual", body.reason[:200]))

    @r.post("/jobs/{job_id}/cancel")
    def cancel(job_id: int):
        j = store.job(job_id)
        if not j or j["status"] not in ("queued", "running"):
            raise HTTPException(409, "job is not queued or running")
        if j["status"] == "queued":
            store.update_job(job_id, status="cancelled", finished=time.time(), decision="cancelled")
        else:
            store.update_job(job_id, status="cancelling")
        return store.job(job_id)

    @r.get("/models")
    def models():
        return {"versions": registry.versions(), "champion": registry.alias_version(CHAMPION)}

    @r.post("/models/{version}/promote")
    def promote(version: str):
        found = {v["version"]: v for v in registry.versions()}.get(version)
        if not found:
            raise HTTPException(404, "no such version")
        if found["tags"].get("artifacts") == "pruned":
            raise HTTPException(409, f"v{version}'s model files were removed by the retention policy")
        old = registry.promote(version)
        store.event("promote", {"version": version, "previous": old, "by": "dashboard", "auto": False})
        rec.refresh()
        return {"champion": version, "previous": old, "serving": rec.bundle.version if rec.bundle else None}

    @r.post("/rollback")
    def rollback():
        try:
            new, old = registry.rollback()
        except ValueError as e:
            raise HTTPException(409, str(e))
        store.event("rollback", {"version": new, "demoted": old, "by": "dashboard"})
        rec.refresh()
        return {"champion": new, "demoted": old, "serving": rec.bundle.version if rec.bundle else None}

    @r.post("/reload")
    def reload():
        changed = rec.refresh(force=True)
        return {"reloaded": changed, "serving": rec.bundle.version if rec.bundle else None,
                "error": rec.last_error}

    @r.get("/events")
    def events(limit: int = Query(40, le=200)):
        return store.events(limit)

    return r
