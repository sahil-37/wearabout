"""Offline retrieval evaluation.

Protocol: every image in the public test split is used as a query against the
whole public catalog (the query itself excluded). A retrieved item counts as
relevant when it has the same article type and the same colour as the query,
which is what a shopper means by "the same kind of thing".

Metrics reported:
* mAP@10: mean average precision over the top 10 (the main gate metric)
* recall@1 / recall@10: share of queries with a relevant item in the top k
* category_precision@10: share of the top 10 in the query's category
* mAP@10 per category, used by the promotion gate to catch regressions
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wearabout.catalog import CATEGORIES

K = 10


def retrieval_metrics(emb: np.ndarray, df: pd.DataFrame, k: int = K) -> dict:
    df = df.reset_index(drop=True)
    q_idx = np.where(df.split.to_numpy() == "test")[0]
    labels = (df.article_type + "|" + df.colour).to_numpy()
    cats = df.category.to_numpy()

    sims = emb[q_idx] @ emb.T
    sims[np.arange(len(q_idx)), q_idx] = -np.inf  # drop the query itself
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    order = np.take_along_axis(sims, top, 1).argsort(1)[:, ::-1]
    top = np.take_along_axis(top, order, 1)

    rel = labels[top] == labels[q_idx][:, None]
    n_rel = np.array([(labels == labels[i]).sum() - 1 for i in q_idx])
    has_rel = n_rel > 0
    prec_at = np.cumsum(rel, 1) / np.arange(1, k + 1)
    ap = (prec_at * rel).sum(1) / np.minimum(np.maximum(n_rel, 1), k)

    per_cat = {}
    for c in CATEGORIES:
        m = has_rel & (cats[q_idx] == c)
        if m.any():
            per_cat[c] = round(float(ap[m].mean()), 4)

    top1 = sims[np.arange(len(q_idx)), top[:, 0]]
    return {
        "map_at_10": round(float(ap[has_rel].mean()), 4),
        "recall_at_1": round(float(rel[has_rel, 0].mean()), 4),
        "recall_at_10": round(float(rel[has_rel].any(1).mean()), 4),
        "category_precision_at_10": round(float((cats[top] == cats[q_idx][:, None]).mean()), 4),
        "per_category_map_at_10": per_cat,
        "n_queries": int(has_rel.sum()),
        "top1_similarity_mean": round(float(top1.mean()), 4),
    }


def feedback_pair_accuracy(q_emb: dict, item_emb: dict, feedback: list[dict]) -> tuple[float | None, int]:
    """Share of (liked, disliked) pairs for the same query crop ranked correctly.

    ``q_emb`` maps (request_id, det_idx) -> embedding, ``item_emb`` maps
    item_id -> embedding. Returns (accuracy or None, number of pairs).
    """
    by_query: dict = {}
    for f in feedback:
        by_query.setdefault((f["request_id"], f["det_idx"]), []).append(f)
    correct = total = 0
    for key, rows in by_query.items():
        if key not in q_emb:
            continue
        likes = [r["item_id"] for r in rows if r["label"] > 0 and r["item_id"] in item_emb]
        dislikes = [r["item_id"] for r in rows if r["label"] < 0 and r["item_id"] in item_emb]
        for a in likes:
            for b in dislikes:
                total += 1
                correct += float(q_emb[key] @ item_emb[a]) > float(q_emb[key] @ item_emb[b])
    return (round(correct / total, 4) if total else None), total
