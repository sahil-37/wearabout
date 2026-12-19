"""The whole MLOps loop on a tiny synthetic catalog.

bootstrap (baseline + first model) -> API serves the champion -> user feedback
-> feedback trigger fires -> retraining job -> gate -> promotion -> API hot
reload -> rollback.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from wearabout.db import Store
from wearabout.registry import CHAMPION, Registry
from wearabout.training.pipeline import run_job
from wearabout.triggers import enqueue_fired, evaluate

ADMIN = {"X-Admin-Token": "test-token"}


@pytest.fixture()
def system(env):
    store = Store(env.db_path)
    registry = Registry(env.tracking_uri, env.model_name, env.model_cache)
    for kind in ("baseline", "train"):
        run_job(store.job(store.enqueue(kind, "bootstrap", "test")), store, env, registry)
    from wearabout.api.app import create_app

    app = create_app(env, start_reloader=False)
    with TestClient(app) as client:
        yield env, store, registry, client, app


def test_bootstrap_registers_and_promotes(system):
    _, store, registry, client, _ = system
    jobs = {j["kind"]: j for j in store.jobs()}
    assert jobs["baseline"]["status"] == "succeeded" and jobs["train"]["status"] == "succeeded"
    assert registry.alias_version(CHAMPION) == "2"
    assert jobs["train"]["metrics"]["onnx_max_abs_diff"] < 1e-3
    health = client.get("/api/health").json()
    assert health == {**health, "status": "ok", "model_version": "2"}


def test_find_similar_and_feedback_validation(system, sample_image_bytes):
    _, store, _, client, _ = system
    r = client.post("/api/v1/find-similar", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")},
                    data={"top_k": 5, "gender": "all"})
    assert r.status_code == 200, r.text
    body = r.json()
    item = body["items"][0]
    assert item["source"] == "whole_image" and len(item["results"]) == 5
    assert item["category"] in {"topwear", "bottomwear", "footwear", "eyewear", "handbag"}
    res = item["results"][0]
    assert res["image_url"] == f"/api/v1/items/{res['item_id']}/image"
    assert client.get(res["image_url"]).status_code == 200

    ok = client.post("/api/v1/feedback", json={"request_id": body["request_id"], "det_idx": 0,
                                               "item_id": res["item_id"], "label": 1})
    assert ok.status_code == 200
    bad = client.post("/api/v1/feedback", json={"request_id": body["request_id"], "det_idx": 0,
                                                "item_id": "not-shown", "label": 1})
    assert bad.status_code == 400
    assert client.post("/api/v1/feedback", json={"request_id": "nope", "det_idx": 0, "item_id": "x",
                                                 "label": 1}).status_code == 404
    assert store.max_feedback_id() == 1


def test_outfit_mode_falls_back_to_whole_image(system, sample_image_bytes):
    _, _, _, client, _ = system
    r = client.post("/api/v1/recommend", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["items"]  # detector or fallback, never empty


def test_rejects_non_images_and_unknown_items(system):
    _, _, _, client, _ = system
    r = client.post("/api/v1/find-similar", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
    for path in ("/api/v1/items/..%2F..%2Fetc%2Fpasswd/image", "/api/v1/items/unknown/image"):
        assert client.get(path).status_code == 404
    # a client-normalised traversal lands on the SPA at most, never on the file
    assert b"root:" not in client.get("/api/v1/items/../../../etc/passwd/image").content


def test_admin_requires_token(system):
    _, _, _, client, _ = system
    assert client.get("/api/admin/overview").status_code == 401
    assert client.get("/api/admin/overview", headers={"X-Admin-Token": "wrong"}).status_code == 401
    ov = client.get("/api/admin/overview", headers=ADMIN).json()
    assert ov["serving"]["version"] == "2" and ov["aliases"]["previous"] == "1"


def test_feedback_trigger_retrains_promotes_reloads_and_rolls_back(system, sample_image_bytes):
    env, store, registry, client, app = system
    # simulate a shopper rating results
    for _ in range(3):
        body = client.post("/api/v1/find-similar", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")},
                           data={"top_k": 4}).json()
        for i, res in enumerate(body["items"][0]["results"][:2]):
            client.post("/api/v1/feedback", json={"request_id": body["request_id"], "det_idx": 0,
                                                  "item_id": res["item_id"], "label": 1 if i == 0 else -1})

    state = evaluate(store, registry, env)
    assert state["triggers"]["feedback"]["fired"] and state["fire"] == ["feedback"]
    job_id = enqueue_fired(store, state)
    assert store.job(job_id)["trigger"] == "feedback"
    assert evaluate(store, registry, env)["blocked"].startswith(f"job {job_id}")  # one job at a time

    result = run_job(store.claim_job(), store, env, registry)
    assert result["version"] == "3"
    assert result["promoted"]  # GATE_MIN_GAIN=-1 in tests
    assert store.job(job_id)["feedback_max_id"] == store.max_feedback_id()
    assert not evaluate(store, registry, env)["triggers"]["feedback"]["fired"]  # counter reset

    # the API picks up the new champion without a restart
    assert app.state.rec.refresh() is True
    assert client.get("/api/health").json()["model_version"] == "3"

    # rollback from the dashboard API
    r = client.post("/api/admin/rollback", headers=ADMIN).json()
    assert r["champion"] == "2" and r["serving"] == "2"
    # and promote again explicitly
    assert client.post("/api/admin/models/3/promote", headers=ADMIN).json()["serving"] == "3"

    models = client.get("/api/admin/models", headers=ADMIN).json()
    assert [v["version"] for v in models["versions"]] == ["3", "2", "1"]
    # retention (KEEP_MODEL_VERSIONS=1): v1 is neither aliased nor newest -> files removed, metrics kept
    v1 = models["versions"][-1]
    assert v1["tags"]["artifacts"] == "pruned" and v1["metrics"]["map_at_10"] > 0
    assert client.post("/api/admin/models/1/promote", headers=ADMIN).status_code == 409
    assert not list(env.model_cache.glob("v*"))  # local store: bundles are used in place, never copied
    assert "wearabout_requests_total" in client.get("/metrics").text
    assert client.get("/api/admin/serving?hours=1", headers=ADMIN).json()["totals"]["requests"] >= 3


def test_manual_job_and_catalog_change_trigger(system):
    env, store, registry, client, _ = system
    j = client.post("/api/admin/jobs", headers=ADMIN, json={"kind": "reindex"}).json()
    assert j["status"] == "queued" and j["trigger"] == "manual"
    assert client.post("/api/admin/jobs", headers=ADMIN, json={"kind": "train"}).status_code == 409
    assert client.post(f"/api/admin/jobs/{j['id']}/cancel", headers=ADMIN).json()["status"] == "cancelled"

    # change the served catalog -> the catalog trigger asks for a reindex
    from tests.conftest import make_catalog

    make_catalog(env.public_dir, per_combo=7, seed=1)
    state = evaluate(store, registry, env)
    assert state["triggers"]["catalog"]["fired"]
    job_id = enqueue_fired(store, state)
    assert store.job(job_id)["kind"] == "reindex"
    result = run_job(store.claim_job(), store, env, registry)
    assert result["promoted"] and not evaluate(store, registry, env)["triggers"]["catalog"]["fired"]


def test_query_photos_without_feedback_are_pruned(system, sample_image_bytes):
    _, store, _, client, _ = system
    rated = client.post("/api/v1/find-similar", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")}).json()
    unrated = client.post("/api/v1/find-similar", files={"file": ("a.jpg", sample_image_bytes, "image/jpeg")}).json()
    client.post("/api/v1/feedback", json={"request_id": rated["request_id"], "det_idx": 0,
                                          "item_id": rated["items"][0]["results"][0]["item_id"], "label": 1})
    assert store.prune_query_crops(max_age_hours=0) == 1
    from pathlib import Path

    assert Path(store.get_query(rated["request_id"], 0)["crop_path"]).exists()  # needed for training
    assert store.get_query(unrated["request_id"], 0)["crop_path"] == ""
