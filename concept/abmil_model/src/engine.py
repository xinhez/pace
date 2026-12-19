import random

import h5py
import numpy as np
import torch
import torch.nn as nn

# bf16 autocast: A100-native, ~2x faster GEMM vs fp32, no GradScaler needed.
_AMP_DTYPE = torch.bfloat16


def _load_feats(path: str, cache: dict | None, device: torch.device) -> torch.Tensor:
    """Load features as fp16 (keeps the dtype from the preload cache).
    Autocast handles mixed-precision casting during the forward pass.
    Falls back to fp32 on CPU where bf16 may not be supported."""
    if cache is not None and path in cache:
        return cache[path].to(device=device, non_blocking=True)
    with h5py.File(path, "r") as h:
        arr = h["features"][:]
    return torch.from_numpy(arr).to(device=device,
                                    dtype=torch.float16 if device.type == "cuda" else torch.float32)


def train_epoch(
    model,
    items,
    optimizer,
    pos_weight,
    device,
    cache=None,
    accum_steps: int = 8,
) -> float:
    """Train one epoch with bf16 autocast and gradient accumulation.

    accum_steps: number of slides whose gradients are accumulated before an
    optimizer step.  Equivalent to mini-batch training; does not change the
    effective loss landscape (just reduces per-step noise).
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    random.shuffle(items)
    total_loss = 0.0
    n = len(items)
    use_amp = device.type == "cuda"

    optimizer.zero_grad(set_to_none=True)

    for i, (path, label) in enumerate(items):
        feats = _load_feats(path, cache, device)
        lbl = torch.tensor([label], dtype=torch.float32, device=device)

        with torch.autocast(device_type=device.type, dtype=_AMP_DTYPE, enabled=use_amp):
            loss = criterion(model(feats), lbl) / accum_steps

        loss.backward()
        total_loss += loss.item() * accum_steps

        # Step when accumulation buffer is full or at the last slide
        if (i + 1) % accum_steps == 0 or (i + 1) == n:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / n


@torch.no_grad()
def evaluate(model, items, device, cache=None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type == "cuda"
    probs, labels = [], []
    for path, label in items:
        feats = _load_feats(path, cache, device)
        with torch.autocast(device_type=device.type, dtype=_AMP_DTYPE, enabled=use_amp):
            logit = model(feats)
        probs.append(torch.sigmoid(logit).item())
        labels.append(label)
    return np.array(probs), np.array(labels)
