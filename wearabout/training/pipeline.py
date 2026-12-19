"""The retraining pipeline: one function per job kind.

    baseline  ImageNet backbone, no training. Registered once so the first
              fine-tuned model has something to beat.
    train     Fine-tune the encoder on catalog labels + user feedback
              (warm-started from the champion), export to ONNX, embed the
              catalogs, evaluate, register, gate, promote.
    reindex   Same weights as the champion, fresh catalog embeddings (run
              when the served catalog changes).

Every step reports progress to the job row so the developer dashboard can
show it live, and everything is logged to MLflow.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from wearabout.catalog import catalog_dir, load_catalog, load_manifest
from wearabout.config import Settings
from wearabout.db import Store
from wearabout.registry import CHALLENGER, CHAMPION, Registry
from wearabout.training.evaluate import feedback_pair_accuracy, retrieval_metrics

EXPERIMENT = "wearabout-training"
FEEDBACK_ACC_GAIN = 0.02  # +2 pts on held-out feedback counts as a gain
FEEDBACK_ACC_TOLERANCE = 0.05  # held-out feedback sets are small (~100 pairs, ±4 pts noise)


@dataclass
class JobContext:
    job_id: int
    store: Store
    settings: Settings
    registry: Registry

    def log(self, msg: str) -> None:
        self.store.append_log(self.job_id, msg)

    def progress(self, p: float, stage: str) -> None:
        self.store.update_job(self.job_id, progress=round(p, 3), stage=stage)
        self.log(stage)

    def cancelled(self) -> bool:
        j = self.store.job(self.job_id)
        return bool(j and j["status"] == "cancelling")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def held_out(request_id: str) -> bool:
    """20% of requests (by id hash) are kept out of training to evaluate feedback."""
    return int(hashlib.md5(request_id.encode()).hexdigest(), 16) % 5 == 0


def served_catalogs(s: Settings) -> dict[str, pd.DataFrame]:
    """All catalogs present on disk; public is required (labels for training)."""
    cats = {"public": load_catalog(s.public_dir)}
    if (s.local_dir / "catalog.csv").exists():
        cats["local"] = load_catalog(s.local_dir)
    return cats


def item_lookup(cats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(cats.values(), ignore_index=True).drop_duplicates("item_id").set_index("item_id")


def onnx_session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def onnx_embed(session, paths: list[str], size: int, batch: int = 64) -> np.ndarray:
    from wearabout.training.data import load_batch

    name = session.get_inputs()[0].name
    out = [session.run(None, {name: load_batch(paths[i:i + batch], size)})[0] for i in range(0, len(paths), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1), np.float32)


def evaluate_feedback(session, size: int, feedback: list[dict], items: pd.DataFrame) -> tuple[float | None, int]:
    rows = [f for f in feedback if held_out(f["request_id"]) and f["item_id"] in items.index
            and f.get("crop_path") and Path(f["crop_path"]).exists()]
    if not rows:
        return None, 0
    keys = sorted({(f["request_id"], f["det_idx"]) for f in rows})
    crops = {(f["request_id"], f["det_idx"]): f["crop_path"] for f in rows}
    q = onnx_embed(session, [crops[k] for k in keys], size)
    ids = sorted({f["item_id"] for f in rows})
    e = onnx_embed(session, [items.loc[i, "image_path"] for i in ids], size)
    return feedback_pair_accuracy(dict(zip(keys, q)), dict(zip(ids, e)), rows)


def gate(candidate: dict, champion: dict | None, s: Settings, require_gain: bool = True) -> dict:
    """Promotion rule. Returns {'passed': bool, 'checks': [...]}.

    1. non-inferior: mAP@10 >= champion - tolerance
    2. no category regresses by more than ``gate_category_drop``
    3. held-out feedback pair accuracy (when both models have it) not down
       by more than 5 points
    4. (train jobs) a real gain: mAP@10 up by ``gate_min_gain`` or feedback
       pair accuracy up by 2 points
    """
    if champion is None:
        return {"passed": True, "checks": [{"name": "first model", "passed": True, "detail": "no champion yet"}]}
    checks = []
    d = candidate["map_at_10"] - champion["map_at_10"]
    checks.append({"name": "non-inferior mAP@10", "passed": d >= -s.gate_tolerance,
                   "detail": f"{candidate['map_at_10']:.4f} vs {champion['map_at_10']:.4f} ({d:+.4f})"})
    drops = {c: champion["per_category_map_at_10"].get(c, 0) - v
             for c, v in candidate["per_category_map_at_10"].items()}
    worst = max(drops, key=drops.get) if drops else None
    checks.append({"name": "no category regression",
                   "passed": not drops or drops[worst] <= s.gate_category_drop,
                   "detail": f"worst: {worst} {-drops[worst]:+.4f}" if worst else "n/a"})
    fb_c, fb_p = candidate.get("feedback_pair_acc"), champion.get("feedback_pair_acc")
    if fb_c is not None and fb_p is not None:
        checks.append({"name": "non-inferior feedback accuracy", "passed": fb_c >= fb_p - FEEDBACK_ACC_TOLERANCE,
                       "detail": f"{fb_c:.3f} vs {fb_p:.3f} ({fb_c - fb_p:+.3f})"})
    if require_gain:
        fb_gain = fb_c is not None and fb_p is not None and fb_c - fb_p >= FEEDBACK_ACC_GAIN
        detail = f"mAP@10 {d:+.4f}"
        if fb_c is not None and fb_p is not None:
            detail += f", feedback acc {fb_c:.3f} vs {fb_p:.3f}"
        checks.append({"name": "measurable gain", "passed": d >= s.gate_min_gain or fb_gain, "detail": detail})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def ensure_experiment(s: Settings) -> None:
    """Create the experiment with artifacts under data/mlops (local mode) or on the server."""
    import mlflow

    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        local = not s.mlflow_uri.startswith("http")
        mlflow.create_experiment(EXPERIMENT,
                                 artifact_location=(s.mlops_dir / "artifacts").as_uri() if local else None)
    mlflow.set_experiment(EXPERIMENT)


def flat_metrics(m: dict) -> dict:
    out = {k: v for k, v in m.items() if isinstance(v, (int, float)) and v is not None}
    out.update({f"map_at_10_{c}": v for c, v in m.get("per_category_map_at_10", {}).items()})
    return out


# --------------------------------------------------------------------------
# bundle construction
# --------------------------------------------------------------------------
def half_state(module) -> dict:
    """fp16 copy of a state dict: the warm-start checkpoint at half the size."""
    return {k: v.half() if v.is_floating_point() else v for k, v in module.state_dict().items()}


def export_onnx(model, size: int, path: Path) -> float:
    """Export to ONNX and return the max abs difference vs PyTorch on a random batch."""
    import torch

    model = model.cpu().eval()
    x = torch.randn(4, 3, size, size)
    torch.onnx.export(model, x, str(path), input_names=["images"], output_names=["embedding"],
                      dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)
    with torch.no_grad():
        ref = model(x).numpy()
    got = onnx_session(path).run(None, {"images": x.numpy()})[0]
    return float(np.abs(ref - got).max())


def write_embeddings(bundle: Path, embed_fn: Callable[[list[str]], np.ndarray],
                     cats: dict[str, pd.DataFrame], ctx: JobContext, p0: float, p1: float) -> dict:
    info = {}
    for i, (src, df) in enumerate(cats.items()):
        ctx.progress(p0 + (p1 - p0) * i / len(cats), f"embedding {src} catalog ({len(df)} items)")
        emb = embed_fn(df.image_path.tolist())
        np.save(bundle / f"embeddings_{src}.npy", emb)
        (bundle / f"ids_{src}.json").write_text(json.dumps(df.item_id.tolist()))
        man = load_manifest(catalog_dir(ctx.settings, src))
        info[src] = {"hash": man["hash"], "n_items": int(len(df))}
    return info


def finish(ctx: JobContext, bundle: Path, config: dict, metrics: dict, params: dict, kind: str,
           trigger: str, history: list[dict] | None = None, require_gain: bool = True) -> dict:
    """Log to MLflow, register, gate against the champion, maybe promote."""
    import mlflow

    s, reg = ctx.settings, ctx.registry
    (bundle / "config.json").write_text(json.dumps(config, indent=2))
    (bundle / "eval.json").write_text(json.dumps(metrics, indent=2))

    champ_v = reg.alias_version(CHAMPION)
    champ_metrics = None
    if champ_v:
        champ_metrics = dict(reg.bundle_eval(champ_v))
        # re-score the champion on today's held-out feedback so the comparison is fair
        if metrics.get("feedback_pair_acc") is not None:
            cdir = reg.download(champ_v)
            ccfg = json.loads((cdir / "config.json").read_text())
            acc, _ = evaluate_feedback(onnx_session(cdir / "encoder.onnx"), ccfg["img_size"],
                                       ctx.store.feedback_since(0), item_lookup(served_catalogs(s)))
            champ_metrics["feedback_pair_acc"] = acc
    decision = gate(metrics, champ_metrics, s, require_gain=require_gain)

    ctx.progress(0.92, "logging run to MLflow")
    ensure_experiment(s)
    with mlflow.start_run(run_name=f"job-{ctx.job_id}-{kind}") as run:
        mlflow.set_tags({"job_id": ctx.job_id, "kind": kind, "trigger": trigger,
                         "gate": "passed" if decision["passed"] else "failed",
                         "champion_at_eval": champ_v or "none"})
        mlflow.log_params(params)
        for h in history or []:
            mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=h["epoch"])
        mlflow.log_metrics(flat_metrics(metrics))
        mlflow.log_dict(decision, "gate.json")
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
        run_id = run.info.run_id

    version = reg.register(run_id, tags={"kind": kind, "trigger": trigger, "job_id": ctx.job_id,
                                         "gate": "passed" if decision["passed"] else "failed"})
    reg.set_alias(CHALLENGER, version)
    ctx.log(f"registered {reg.name} v{version} (run {run_id[:8]})")

    promoted = False
    if decision["passed"] and (s.auto_promote or champ_v is None):
        old = reg.promote(version)
        promoted = True
        ctx.store.event("promote", {"version": version, "previous": old, "by": f"job {ctx.job_id}", "auto": True})
        ctx.log(f"promoted v{version} to champion (was v{old})" if old else f"v{version} is the first champion")
    elif decision["passed"]:
        ctx.log("gate passed; AUTO_PROMOTE is off, waiting for manual promotion")
    else:
        ctx.log("gate failed; champion unchanged: " +
                "; ".join(f"{c['name']}: {c['detail']}" for c in decision["checks"] if not c["passed"]))

    return {"version": version, "run_id": run_id, "metrics": metrics, "champion_metrics": champ_metrics,
            "gate": decision, "promoted": promoted,
            "decision": "promoted" if promoted else ("awaiting promotion" if decision["passed"] else "rejected")}


# --------------------------------------------------------------------------
# job kinds
# --------------------------------------------------------------------------
def run_baseline(ctx: JobContext, trigger: str) -> dict:
    import torch

    from wearabout.training.model import Encoder
    from wearabout.training.train import embed, pick_device

    s = ctx.settings
    cats = served_catalogs(s)
    device = pick_device(s.device)
    model = Encoder(s.backbone, emb_dim=None, pretrained=s.backbone != "tiny").to(device)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        ctx.progress(0.1, "exporting ImageNet baseline to ONNX")
        diff = export_onnx(model, s.img_size, bundle / "encoder.onnx")
        torch.save({"model": half_state(model), "classes": None, "proxy": None, "backbone": s.backbone,
                    "emb_dim": None}, bundle / "encoder.pt")
        model.to(device)
        info = write_embeddings(bundle, lambda p: embed(model, p, s.img_size, device), cats, ctx, 0.2, 0.8)
        ctx.progress(0.85, "evaluating on the public test split")
        emb = np.load(bundle / "embeddings_public.npy")
        metrics = retrieval_metrics(emb, cats["public"])
        metrics["onnx_max_abs_diff"] = diff
        config = {"kind": "baseline", "backbone": s.backbone, "emb_dim": model.emb_dim, "img_size": s.img_size,
                  "parent": "imagenet", "catalogs": info, "created": time.time(), "feedback_max_id": 0}
        return finish(ctx, bundle, config, metrics,
                      {"backbone": s.backbone, "img_size": s.img_size, "trained": False}, "baseline", trigger,
                      require_gain=False)


def run_train(ctx: JobContext, trigger: str) -> dict:
    import torch

    from wearabout.training.data import FeedbackPair, build_label_space, label_index
    from wearabout.training.model import Encoder, ProxyLoss
    from wearabout.training.train import embed, pick_device, train_encoder

    s, reg = ctx.settings, ctx.registry
    cats = served_catalogs(s)
    public = cats["public"]
    train_df = public[public.split == "train"]
    classes, class_cat = build_label_space(train_df)
    labels = [label_index(classes, a, c) for a, c in zip(train_df.article_type, train_df.colour)]

    # feedback -> training pairs (held-out requests excluded)
    items = item_lookup(cats)
    feedback = ctx.store.feedback_since(0)
    fb_max = max((f["id"] for f in feedback), default=0)
    pairs = []
    for f in feedback:
        if held_out(f["request_id"]) or f["item_id"] not in items.index:
            continue
        if not f.get("crop_path") or not Path(f["crop_path"]).exists():
            continue
        it = items.loc[f["item_id"]]
        pairs.append(FeedbackPair(f["crop_path"], it.image_path, int(f["label"]),
                                  label_index(classes, it.article_type, it.colour)))
    ctx.log(f"{len(train_df)} catalog images, {len(classes)} label classes, "
            f"{len(pairs)} feedback pairs for training ({len(feedback)} feedback rows total)")

    # warm start from the champion when it is a fine-tuned model of the same backbone
    device = pick_device(s.device)
    model = Encoder(s.backbone, 128, pretrained=s.backbone != "tiny")
    proxy = ProxyLoss(len(classes), 128)
    parent, epochs = "imagenet", s.epochs
    champ_v = reg.alias_version(CHAMPION)
    if champ_v:
        ckpt = torch.load(reg.download(champ_v) / "encoder.pt", map_location="cpu", weights_only=False)
        if ckpt.get("emb_dim") == 128 and ckpt.get("backbone") == s.backbone:
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
            if ckpt.get("classes") == classes:
                proxy.load_state_dict({k: v.float() for k, v in ckpt["proxy"].items()})
            parent, epochs = f"v{champ_v}", s.finetune_epochs
    ctx.log(f"device={device}, start from {parent}, {epochs} epochs")

    def on_epoch(ep: int, rec: dict) -> None:
        ctx.progress(0.05 + 0.6 * ep / epochs,
                     f"epoch {ep}/{epochs}: proxy loss {rec['loss_proxy']:.3f}"
                     + (f", feedback loss {rec['loss_feedback']:.3f}" if "loss_feedback" in rec else "")
                     + f" ({rec['seconds']}s)")

    ctx.progress(0.05, "training")
    history = train_encoder(model, proxy, train_df.image_path.tolist(), labels, pairs, epochs=epochs,
                            size=s.img_size, batch_size=s.batch_size, device=device, on_epoch=on_epoch,
                            should_stop=ctx.cancelled)

    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        ctx.progress(0.67, "exporting to ONNX and checking parity with PyTorch")
        torch.save({"model": half_state(model.cpu()), "proxy": half_state(proxy.cpu()), "classes": classes,
                    "backbone": s.backbone, "emb_dim": 128}, bundle / "encoder.pt")
        diff = export_onnx(model, s.img_size, bundle / "encoder.onnx")
        if diff > 1e-3:
            raise RuntimeError(f"ONNX export does not match PyTorch (max abs diff {diff:.2e})")
        model.to(device)
        info = write_embeddings(bundle, lambda p: embed(model, p, s.img_size, device), cats, ctx, 0.7, 0.85)
        ctx.progress(0.87, "evaluating on the public test split and held-out feedback")
        metrics = retrieval_metrics(np.load(bundle / "embeddings_public.npy"), public)
        acc, n_pairs = evaluate_feedback(onnx_session(bundle / "encoder.onnx"), s.img_size, feedback, items)
        metrics.update({"feedback_pair_acc": acc, "feedback_eval_pairs": n_pairs, "onnx_max_abs_diff": diff})
        ctx.log(f"mAP@10 {metrics['map_at_10']:.4f}, recall@10 {metrics['recall_at_10']:.4f}"
                + (f", feedback pair acc {acc:.3f} on {n_pairs} pairs" if acc is not None else ""))
        config = {"kind": "train", "backbone": s.backbone, "emb_dim": 128, "img_size": s.img_size,
                  "classes": classes, "class_category": class_cat, "parent": parent, "catalogs": info,
                  "created": time.time(), "feedback_max_id": fb_max}
        params = {"backbone": s.backbone, "img_size": s.img_size, "epochs": epochs, "batch_size": s.batch_size,
                  "parent": parent, "n_train_images": len(train_df), "n_classes": len(classes),
                  "n_feedback_pairs": len(pairs), "device": str(device)}
        result = finish(ctx, bundle, config, metrics, params, "train", trigger, history)
    result["feedback_max_id"] = fb_max
    return result


def run_reindex(ctx: JobContext, trigger: str) -> dict:
    s, reg = ctx.settings, ctx.registry
    champ_v = reg.alias_version(CHAMPION)
    if not champ_v:
        raise RuntimeError("nothing to reindex: no champion yet")
    src = reg.download(champ_v)
    cfg = json.loads((src / "config.json").read_text())
    cats = served_catalogs(s)
    session = onnx_session(src / "encoder.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        for f in ("encoder.onnx", "encoder.pt"):
            shutil.copy(src / f, bundle / f)
        info = write_embeddings(bundle, lambda p: onnx_embed(session, p, cfg["img_size"]), cats, ctx, 0.1, 0.8)
        ctx.progress(0.85, "evaluating")
        metrics = retrieval_metrics(np.load(bundle / "embeddings_public.npy"), cats["public"])
        config = {**cfg, "kind": "reindex", "parent": f"v{champ_v}", "catalogs": info, "created": time.time()}
        return finish(ctx, bundle, config, metrics, {"parent": f"v{champ_v}", "reindex": True}, "reindex", trigger,
                      require_gain=False)


RUNNERS = {"baseline": run_baseline, "train": run_train, "reindex": run_reindex}


def run_job(job: dict, store: Store, settings: Settings, registry: Registry) -> dict:
    ctx = JobContext(job["id"], store, settings, registry)
    ctx.log(f"starting {job['kind']} job (trigger: {job['trigger']}; {job['reason']})")
    result = RUNNERS[job["kind"]](ctx, job["trigger"])
    if pruned := registry.apply_retention(settings.keep_versions):
        ctx.log(f"retention: removed model files of v{', v'.join(pruned)} (metrics stay in MLflow)")
    store.update_job(job["id"], status="succeeded", finished=time.time(), progress=1.0, stage="done",
                     version=result["version"], run_id=result["run_id"], metrics=result["metrics"],
                     champion_metrics=result["champion_metrics"], gate=result["gate"],
                     decision=result["decision"], feedback_max_id=result.get("feedback_max_id"))
    return result
