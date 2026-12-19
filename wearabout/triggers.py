"""Retraining triggers and drift statistics.

The worker calls :func:`evaluate` every poll; the dashboard calls it to show
how close each trigger is to firing. A trigger only enqueues a job when no
job is queued or running and the cooldown since the last automatic job has
passed (manual jobs ignore the cooldown).

    feedback  new thumbs up/down since the last training >= FEEDBACK_TRIGGER
    drift     PSI of live top-1 similarity, or of the detected-category mix,
              between the first and the latest DRIFT_WINDOW requests served
              by the current champion >= DRIFT_PSI_THRESHOLD
    schedule  last successful training older than RETRAIN_SCHEDULE_HOURS
    catalog   the served catalog's hash differs from the one the champion
              indexed -> a cheap reindex job instead of training
"""
from __future__ import annotations

import json
import time

import numpy as np

from wearabout.catalog import CATEGORIES, catalog_dir, load_manifest
from wearabout.config import Settings
from wearabout.db import Store
from wearabout.registry import CHAMPION, Registry

SIM_BINS = np.linspace(0, 1, 11)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population stability index between two histograms (counts or shares)."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e = e / e.sum() if e.sum() else e
    a = a / a.sum() if a.sum() else a
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def sim_hist(values: list[float]) -> list[int]:
    return np.histogram(np.clip(values, 0, 1), bins=SIM_BINS)[0].tolist()


def cat_hist(rows: list[dict]) -> list[int]:
    counts = dict.fromkeys(CATEGORIES, 0)
    for r in rows:
        for c in r["categories"] or []:
            if c in counts:
                counts[c] += 1
    return list(counts.values())


def drift_report(store: Store, version: str | None, window: int) -> dict:
    """Compare the first and the latest ``window`` requests of ``version``."""
    if not version:
        return {"ready": False, "n": 0, "needed": 2 * window}
    rows = store.query("SELECT ts, top1, categories FROM requests WHERE model_version=? AND status='ok' "
                       "AND top1 IS NOT NULL ORDER BY ts", (version,))
    n = len(rows)
    if n < 2 * window:
        return {"ready": False, "n": n, "needed": 2 * window}
    ref, cur = rows[:window], rows[-window:]
    ref_s, cur_s = sim_hist([r["top1"] for r in ref]), sim_hist([r["top1"] for r in cur])
    ref_c, cur_c = cat_hist(ref), cat_hist(cur)
    return {
        "ready": True, "n": n, "needed": 2 * window,
        "psi_similarity": round(psi(ref_s, cur_s), 4),
        "psi_category": round(psi(ref_c, cur_c), 4),
        "mean_top1_reference": round(float(np.mean([r["top1"] for r in ref])), 4),
        "mean_top1_current": round(float(np.mean([r["top1"] for r in cur])), 4),
        "similarity_bins": SIM_BINS.round(2).tolist(),
        "similarity_reference": ref_s, "similarity_current": cur_s,
        "categories": CATEGORIES, "category_reference": ref_c, "category_current": cur_c,
    }


def evaluate(store: Store, registry: Registry, s: Settings) -> dict:
    """Current state of every trigger. ``fire`` lists the ones that should run now."""
    now = time.time()
    champ = registry.alias_version(CHAMPION)
    last_train = store.last_finished(("train",))
    last_auto = store.query("SELECT MAX(created) AS t FROM jobs WHERE trigger NOT IN ('manual','bootstrap')")[0]["t"]
    cooldown_left = max(0.0, (last_auto or 0) + s.cooldown_minutes * 60 - now)
    active = store.active_job()

    since_id = (last_train or {}).get("feedback_max_id") or 0
    new_fb = store.query("SELECT COUNT(*) AS n FROM feedback WHERE id > ?", (since_id,))[0]["n"]
    drift = drift_report(store, champ, s.drift_window)
    drift_value = max(drift.get("psi_similarity", 0), drift.get("psi_category", 0)) if drift["ready"] else None
    age_h = (now - last_train["finished"]) / 3600 if last_train else None

    catalog_state = {"served": s.catalog_source, "hash": None, "indexed_hash": None}
    try:
        catalog_state["hash"] = load_manifest(catalog_dir(s))["hash"]
    except FileNotFoundError:
        pass
    if champ:
        try:
            cfg = json.loads((registry.download(champ) / "config.json").read_text())
            catalog_state["indexed_hash"] = cfg["catalogs"].get(s.catalog_source, {}).get("hash")
        except Exception:  # registry briefly unavailable: just do not fire
            catalog_state["indexed_hash"] = catalog_state["hash"]

    triggers = {
        "feedback": {"value": new_fb, "threshold": s.feedback_trigger, "fired": new_fb >= s.feedback_trigger,
                     "detail": f"{new_fb} new feedback since last training"},
        "drift": {"value": drift_value, "threshold": s.drift_psi,
                  "fired": drift_value is not None and drift_value >= s.drift_psi,
                  "detail": (f"PSI similarity {drift['psi_similarity']}, category {drift['psi_category']}"
                             if drift["ready"] else f"collecting: {drift['n']}/{drift['needed']} requests")},
        "schedule": {"value": round(age_h, 2) if age_h is not None else None, "threshold": s.schedule_hours,
                     "fired": age_h is not None and age_h >= s.schedule_hours,
                     "detail": f"last training {age_h:.1f} h ago" if age_h is not None else "no training yet"},
        "catalog": {"value": catalog_state["hash"], "threshold": catalog_state["indexed_hash"],
                    "fired": bool(champ and catalog_state["hash"] and
                                  catalog_state["hash"] != catalog_state["indexed_hash"]),
                    "detail": f"served {s.catalog_source} catalog {catalog_state['hash']}, "
                              f"champion indexed {catalog_state['indexed_hash']}"},
    }
    blocked = None
    if not champ:
        blocked = "no champion yet (bootstrap pending)"
    elif active:
        blocked = f"job {active['id']} is {active['status']}"
    elif cooldown_left > 0:
        blocked = f"cooldown: {cooldown_left / 60:.0f} min left"
    fire = [] if blocked else [k for k, t in triggers.items() if t["fired"]]
    return {"triggers": triggers, "fire": fire, "blocked": blocked, "champion": champ,
            "cooldown_seconds_left": round(cooldown_left), "drift": drift}


def enqueue_fired(store: Store, state: dict) -> int | None:
    """Turn fired triggers into one job: catalog change -> reindex, else train."""
    fire = state["fire"]
    if not fire:
        return None
    t = state["triggers"]
    if fire == ["catalog"]:
        return store.enqueue("reindex", "catalog", t["catalog"]["detail"])
    main = next(k for k in ("feedback", "drift", "schedule", "catalog") if k in fire)
    return store.enqueue("train", main, "; ".join(t[k]["detail"] for k in fire))
