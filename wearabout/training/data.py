"""Torch datasets for catalog images and user feedback pairs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from wearabout.preprocess import MEAN, STD, open_image, pad_square, to_array

MIN_LABEL_COUNT = 5


def fine_label(article_type: str, colour: str) -> str:
    return f"{article_type}|{colour}"


def build_label_space(train: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Classes for the proxy loss.

    An (article type, colour) pair becomes its own class when it has at least
    ``MIN_LABEL_COUNT`` training images; rarer pairs fall back to the article
    type alone ("Clutches|*"). Returns the class list and class -> category.
    """
    fine = train.article_type + "|" + train.colour
    counts = fine.value_counts()
    keep = set(counts[counts >= MIN_LABEL_COUNT].index)
    classes = sorted(keep | {f"{a}|*" for a in train.article_type.unique()})
    at_cat = train.groupby("article_type").category.agg(lambda s: s.mode().iloc[0]).to_dict()
    return classes, {c: at_cat[c.split("|")[0]] for c in classes}


def label_index(classes: list[str], article_type: str, colour: str) -> int:
    lookup = {c: i for i, c in enumerate(classes)}
    if not article_type:
        return -1
    return lookup.get(fine_label(article_type, colour), lookup.get(f"{article_type}|*", -1))


def train_transform(size: int) -> T.Compose:
    # no hue jitter: colour is part of the label
    return T.Compose([
        T.Lambda(pad_square),
        T.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(10, fill=255)], p=0.3),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
        T.ToTensor(),
        T.Normalize(MEAN.tolist(), STD.tolist()),
    ])


class CatalogDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], size: int, augment: bool = True):
        self.paths, self.labels = paths, labels
        self.size = size
        self.tf = train_transform(size) if augment else None

    def __len__(self) -> int:
        return len(self.paths)

    def load(self, path: str) -> torch.Tensor:
        img = open_image(path)
        return self.tf(img) if self.tf else torch.from_numpy(to_array(img, self.size))

    def __getitem__(self, i: int):
        return self.load(self.paths[i]), self.labels[i]


@dataclass
class FeedbackPair:
    crop_path: str
    item_path: str
    label: int  # +1 liked, -1 disliked
    item_class: int  # proxy class of the item, -1 if unknown (e.g. local catalog)


class FeedbackDataset(CatalogDataset):
    def __init__(self, pairs: list[FeedbackPair], size: int):
        super().__init__([], [], size, augment=True)
        self.pairs = pairs
        self.plain = T.Compose([T.Lambda(pad_square), T.Resize((size, size)), T.ToTensor(),
                                T.Normalize(MEAN.tolist(), STD.tolist())])

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        p = self.pairs[i]
        crop = self.tf(open_image(p.crop_path))
        item = self.plain(open_image(p.item_path))
        return crop, item, p.label, p.item_class


def load_batch(paths: list[str], size: int) -> np.ndarray:
    return np.stack([to_array(open_image(p), size) for p in paths])

