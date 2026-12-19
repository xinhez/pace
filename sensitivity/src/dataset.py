import csv
import glob
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def preload_features(
    items: list,
    dtype: torch.dtype = torch.float16,
    log_fn=print,
) -> dict[str, torch.Tensor]:
    """
    Load all feature tensors from h5 files into a RAM dict upfront.
    Stores as fp16 by default (~half the memory of fp32).
    Returns {h5_path: tensor(N, D)}.
    """
    cache: dict[str, torch.Tensor] = {}
    n = len(items)
    for i, (path, _) in enumerate(items):
        if path in cache:
            continue
        with h5py.File(path, "r") as h:
            t = torch.from_numpy(h["features"][:]).to(dtype)
        cache[path] = t
        if (i + 1) % 200 == 0 or (i + 1) == n:
            gb = sum(v.numel() * v.element_size() for v in cache.values()) / 1e9
            log_fn(f"  preloaded {i+1}/{n} slides  ({gb:.1f} GB RAM)")
    return cache


def build_feat_index(feat_dir: str) -> dict[str, str]:
    """Return {slide_stem: h5_path} by scanning nested subdirs."""
    idx = {}
    for h5 in glob.glob(os.path.join(feat_dir, "**", "*.h5"), recursive=True):
        stem = os.path.splitext(os.path.basename(h5))[0]
        idx[stem] = h5
    return idx


def load_split_items(
    train_csv: str,
    all_csv: str,
    feat_index: dict[str, str],
) -> tuple[list, list]:
    """Return (train_items, test_items) where each item is (h5_path, label)."""
    train_stems = set()
    with open(train_csv) as f:
        for row in csv.DictReader(f):
            train_stems.add(os.path.splitext(row["filename"])[0])

    all_label: dict[str, int] = {}
    with open(all_csv) as f:
        for row in csv.DictReader(f, delimiter=";"):
            stem = os.path.splitext(row["filename"])[0]
            all_label[stem] = 1 if row["global_relapse"] == "YES" else 0

    train_items, test_items = [], []
    missing = 0
    for stem, lbl in all_label.items():
        if stem not in feat_index:
            missing += 1
            continue
        item = (feat_index[stem], lbl)
        if stem in train_stems:
            train_items.append(item)
        else:
            test_items.append(item)

    if missing:
        print(f"  [warn] {missing} slides have no feature file — skipped")
    return train_items, test_items


class WSIBagDataset(Dataset):
    def __init__(self, items: list):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with h5py.File(path, "r") as h:
            feats = torch.from_numpy(h["features"][:].astype(np.float32))
        return feats, label
