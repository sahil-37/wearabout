"""Training worker: watches the triggers and runs queued jobs.

    python -m wearabout.worker            # run forever
    python -m wearabout.worker --once     # bootstrap / drain the queue, then exit

On first start it prepares the public catalog if missing and queues a
bootstrap: the ImageNet baseline, then the first fine-tuned model.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import time
import traceback

from wearabout.catalog import build_public_catalog
from wearabout.config import get_settings
from wearabout.db import Store
from wearabout.registry import CHAMPION, Registry
from wearabout.training.pipeline import run_job
from wearabout.triggers import enqueue_fired, evaluate

log = logging.getLogger("wearabout.worker")
_stop = False


def _handle_stop(*_):
    global _stop
    _stop = True


def ensure_catalog(s) -> None:
    if (s.public_dir / "catalog.csv").exists():
        return
    log.info("public catalog missing: downloading and building it (one-off)")
    build_public_catalog(s, per_category=s.per_category)


def bootstrap(store: Store, registry: Registry) -> None:
    if registry.alias_version(CHAMPION) or store.active_job():
        return
    store.enqueue("baseline", "bootstrap", "no champion: register the ImageNet baseline")
    store.enqueue("train", "bootstrap", "no champion: train the first fine-tuned encoder")


def execute(job: dict, store: Store, s, registry: Registry) -> None:
    try:
        r = run_job(job, store, s, registry)
        log.info("job %s done: v%s %s", job["id"], r["version"], r["decision"])
    except InterruptedError:
        store.update_job(job["id"], status="cancelled", finished=time.time(), decision="cancelled")
        store.append_log(job["id"], "cancelled")
    except Exception as e:  # keep the worker alive; the job row carries the error
        log.exception("job %s failed", job["id"])
        store.update_job(job["id"], status="failed", finished=time.time(), decision=f"error: {e}")
        store.append_log(job["id"], traceback.format_exc())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="bootstrap and drain the queue, then exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    s = get_settings()
    s.ensure_dirs()
    store = Store(s.db_path)
    registry = Registry(s.tracking_uri, s.model_name, s.model_cache)
    if n := store.fail_stale_jobs():
        log.warning("marked %d interrupted job(s) as failed", n)
    ensure_catalog(s)
    bootstrap(store, registry)

    last_cleanup = 0.0
    while not _stop:
        store.set_kv("worker_heartbeat", {"pid": os.getpid()})
        job = store.claim_job()
        if job:
            execute(job, store, s, registry)
            continue
        if args.once:
            break
        if time.time() - last_cleanup > 3600:
            if n := store.prune_query_crops(s.query_crop_hours):
                log.info("removed %d query photo folders with no feedback", n)
            last_cleanup = time.time()
        try:
            state = evaluate(store, registry, s)
            store.set_kv("trigger_state", {k: v for k, v in state.items() if k != "drift"})
            if (job_id := enqueue_fired(store, state)) is not None:
                log.info("trigger(s) %s fired -> job %s", state["fire"], job_id)
                continue
        except Exception:
            log.exception("trigger evaluation failed")
        for _ in range(max(1, int(s.worker_poll_seconds))):  # wake early for manual jobs
            if _stop or store.query("SELECT 1 FROM jobs WHERE status='queued' LIMIT 1"):
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
