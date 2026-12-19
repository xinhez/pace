"""ABMIL with a multiclass head, and the training loop it needs.

The shared VisioMel/src/model.py has a single-logit classifier and
VisioMel/src/engine.py a BCEWithLogitsLoss loop, so 4-way Breslow needs its own head and
loss. Everything else -- gated attention, hidden width, dropout, optimiser, accumulation --
is identical to the binary path, so the two are comparable.

This file is local to work/abmilmorphtargets and does not touch VisioMel/src, which is
shared and owned elsewhere.
"""
import random

import h5py
import numpy as np
import torch
import torch.nn as nn

_AMP = torch.bfloat16


class ABMILMulti(nn.Module):
    """Ilse et al. gated attention with an n_classes output head."""

    def __init__(self, in_dim=768, hidden=256, attn_dim=128, dropout=0.25, n_classes=4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                     nn.Dropout(dropout))
        self.attn_V = nn.Linear(hidden, attn_dim)
        self.attn_U = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, feats, return_attn=False):
        h = self.encoder(feats)
        A = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        A = torch.softmax(self.attn_w(A), dim=0)
        z = (A * h).sum(dim=0, keepdim=True)
        logits = self.classifier(z)                    # (1, n_classes)
        if return_attn:
            return logits, A.squeeze(-1)
        return logits


def _load(path, device):
    with h5py.File(path, "r") as h:
        arr = h["features"][:]
    return torch.from_numpy(arr).to(
        device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)


def train_epoch_multi(model, items, optimizer, class_weight, device, accum_steps=8):
    """One epoch of weighted multiclass training.

    reduction='sum' is required, not a style choice. With the default 'mean',
    CrossEntropyLoss divides by the summed weight of the targets in the batch; slides are
    fed one at a time, so that is w_y * l / w_y = l and the class weighting cancels
    EXACTLY, silently training unweighted. 'sum' over a single sample yields w_y * l,
    which is what the weighting is for. The weights average to 1 by construction
    (sum_c cnt_c * n/(nc*cnt_c) / n = 1), so the overall loss scale is unchanged.
    """
    model.train()
    crit = nn.CrossEntropyLoss(weight=class_weight, reduction="sum")
    random.shuffle(items)
    tot, use_amp = 0.0, device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)
    for i, (path, label) in enumerate(items, 1):
        f = _load(path, device)
        with torch.autocast(device_type=device.type, dtype=_AMP, enabled=use_amp):
            out = model(f)
        loss = crit(out.float(), torch.tensor([label], device=device))
        (loss / accum_steps).backward()
        tot += loss.item()
        if i % accum_steps == 0 or i == len(items):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return tot / max(len(items), 1)


@torch.no_grad()
def evaluate_multi(model, items, device):
    model.eval()
    P, Y, use_amp = [], [], device.type == "cuda"
    for path, label in items:
        f = _load(path, device)
        with torch.autocast(device_type=device.type, dtype=_AMP, enabled=use_amp):
            out = model(f)
        P.append(torch.softmax(out.float(), dim=-1)[0].cpu().numpy())
        Y.append(label)
    return np.array(P), np.array(Y)
