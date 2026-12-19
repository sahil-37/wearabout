"""Image encoder and its training losses.

The encoder is an ImageNet backbone plus a linear projection to a 128-d,
L2-normalised embedding. Cosine similarity between embeddings is the
similarity score shown in the app.

Training signal:
* Normalised-softmax proxy loss over fine labels (article type + colour,
  e.g. "Tshirts|Navy Blue"). Each label has a learned unit-norm proxy and
  the embedding is pulled towards its own proxy, away from the others.
* Feedback loss from thumbs up / thumbs down: a liked (query crop, item) pair
  is pulled together, a disliked pair pushed below a margin. This term is what
  adapts the model to real user photos instead of catalog shots only.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

BACKBONES = {"resnet18": 512, "mobilenet_v3_small": 576, "tiny": 64}


def _backbone(name: str, pretrained: bool) -> nn.Module:
    import torchvision.models as tvm

    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Identity()
        return m
    if name == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Identity()
        return m
    if name == "tiny":  # a few-layer CNN for tests and CI only
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
    raise ValueError(f"unknown backbone {name!r}; choose from {list(BACKBONES)}")


class Encoder(nn.Module):
    def __init__(self, backbone: str = "resnet18", emb_dim: int | None = 128, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = _backbone(backbone, pretrained)
        feat = BACKBONES[backbone]
        # emb_dim=None gives the untrained ImageNet baseline (raw pooled features)
        self.head = nn.Linear(feat, emb_dim) if emb_dim else nn.Identity()
        self.emb_dim = emb_dim or feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), dim=-1)

    def freeze_early(self) -> list[nn.Module]:
        """Freeze the low-level layers; returns the frozen modules (kept in eval mode)."""
        if self.backbone_name == "resnet18":
            b = self.backbone
            frozen = [b.conv1, b.bn1, b.layer1, b.layer2]
        elif self.backbone_name == "mobilenet_v3_small":
            frozen = [self.backbone.features[:7]]
        else:
            frozen = []
        for m in frozen:
            for p in m.parameters():
                p.requires_grad = False
        return frozen


class ProxyLoss(nn.Module):
    """Normalised softmax (a.k.a. NormFace / proxy-NCA++ style) loss."""

    def __init__(self, n_classes: int, emb_dim: int, scale: float = 16.0):
        super().__init__()
        self.proxies = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.scale = scale

    def logits(self, emb: torch.Tensor) -> torch.Tensor:
        return self.scale * emb @ F.normalize(self.proxies, dim=-1).T

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.logits(emb), labels, label_smoothing=0.1)


def feedback_loss(q: torch.Tensor, item: torch.Tensor, label: torch.Tensor, neg_margin: float = 0.3) -> torch.Tensor:
    """label +1: maximise cosine; label -1: push cosine below ``neg_margin``."""
    cos = (q * item).sum(-1)
    pos = (1 - cos) * (label > 0)
    neg = F.relu(cos - neg_margin) * (label < 0)
    return (pos + neg).mean()
