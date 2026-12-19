"""Training loop for the encoder."""
from __future__ import annotations

import itertools
import math
import os
import time
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from wearabout.training.data import CatalogDataset, FeedbackDataset, FeedbackPair
from wearabout.training.model import Encoder, ProxyLoss, feedback_loss


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def embed(model: Encoder, paths: list[str], size: int, device: torch.device, batch: int = 128,
          workers: int = 0) -> np.ndarray:
    model.eval()
    ds = CatalogDataset(paths, [0] * len(paths), size, augment=False)
    dl = DataLoader(ds, batch_size=batch, num_workers=workers)
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in dl]).astype(np.float32)


def train_encoder(
    model: Encoder,
    proxy: ProxyLoss,
    paths: list[str],
    labels: list[int],
    feedback: list[FeedbackPair],
    *,
    epochs: int,
    size: int,
    batch_size: int = 64,
    lr: float = 3e-4,
    feedback_weight: float = 1.0,
    device: torch.device,
    on_epoch: Callable[[int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    seed: int = 0,
) -> list[dict]:
    torch.manual_seed(seed)
    model.to(device)
    proxy.to(device)
    frozen = model.freeze_early()
    workers = int(os.environ.get("TRAIN_WORKERS", min(4, os.cpu_count() or 1)))

    dl = DataLoader(CatalogDataset(paths, labels, size), batch_size=batch_size, shuffle=True,
                    num_workers=workers, drop_last=len(paths) > batch_size, persistent_workers=workers > 0)
    fb_iter = None
    if feedback:
        fb_dl = DataLoader(FeedbackDataset(feedback, size), batch_size=min(16, len(feedback)), shuffle=True,
                           num_workers=min(2, workers))
        fb_iter = itertools.cycle(fb_dl)

    params = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": lr / 3},
        {"params": model.head.parameters(), "lr": lr},
        {"params": proxy.parameters(), "lr": lr * 10},
    ]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for m in frozen:
            m.eval()
        t0, sums, n = time.time(), {"proxy": 0.0, "feedback": 0.0}, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = proxy(model(x), y)
            sums["proxy"] += loss.item()
            if fb_iter is not None:
                crop, item, fl, icls = next(fb_iter)
                crop, item, fl, icls = crop.to(device), item.to(device), fl.to(device), icls.to(device)
                qe, ie = model(crop), model(item)
                fl_loss = feedback_loss(qe, ie, fl)
                # a liked crop also learns the liked item's class: catalog -> street photo adaptation
                liked = (fl > 0) & (icls >= 0)
                if liked.any():
                    fl_loss = fl_loss + proxy(qe[liked], icls[liked])
                loss = loss + feedback_weight * fl_loss
                sums["feedback"] += fl_loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            n += 1
            if should_stop and should_stop():
                raise InterruptedError("training cancelled")
        rec = {"epoch": epoch, "loss_proxy": sums["proxy"] / n, "seconds": round(time.time() - t0, 1)}
        if fb_iter is not None:
            rec["loss_feedback"] = sums["feedback"] / n
        history.append(rec)
        if on_epoch:
            on_epoch(epoch, rec)
    return history
