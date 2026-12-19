"""Prometheus metrics exposed at /metrics."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("wearabout_requests_total", "Recommendation requests", ["endpoint", "status"])
LATENCY = Histogram("wearabout_request_latency_seconds", "End-to-end latency", ["endpoint"],
                    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5))
STAGE = Histogram("wearabout_stage_latency_seconds", "Latency per pipeline stage", ["stage"],
                  buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1))
QUERIES = Histogram("wearabout_queries_per_request", "Garments searched per request", buckets=(0, 1, 2, 3, 4, 5, 6))
TOP1 = Histogram("wearabout_top1_similarity", "Cosine similarity of the best match",
                 buckets=tuple(i / 10 for i in range(11)))
FEEDBACK = Counter("wearabout_feedback_total", "Thumbs up/down received", ["label"])
MODEL_INFO = Gauge("wearabout_model_version", "Version of the model being served (value = version number)")
RELOADS = Counter("wearabout_model_reloads_total", "Hot reloads of the champion model")
JOBS = Gauge("wearabout_jobs", "Training jobs by status", ["status"])


def observe(result: dict, endpoint: str) -> None:
    REQUESTS.labels(endpoint, "ok").inc()
    LATENCY.labels(endpoint).observe(result["latency_ms"] / 1000)
    for stage, ms in result["stages_ms"].items():
        STAGE.labels(stage).observe(ms / 1000)
    QUERIES.observe(len(result["items"]))
    for item in result["items"]:
        if item["results"]:
            TOP1.observe(item["results"][0]["similarity"])
