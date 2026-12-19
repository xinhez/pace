import os
"""MedPMC stage 2 — decide whether a figure is single- or multi-panel.

    python multipanel.py IMAGE_OR_LIST --out multipanel.jsonl [--device cuda]

This is the learned replacement for the hand-written split-or-not gate in
panel_split.py. MedPMC reports F1 96.5 for it, and in their pipeline it — not the
caption, and not a heuristic on box scores — is what decides whether a figure gets
separated at all. Our gate ("<=1 caption label and <=1 strong box") is what kept a
forest plot with explicit (a)/(b) panels whole.

Two-class ViT: class 1 = multi-panel, softmax threshold 0.5, per MedPMC's
`_label_from_positive_score`.

Runs under the caption venv, which has timm:
    $PYTHON
"""
import argparse
import json
from pathlib import Path

import timm
import torch
from PIL import Image

_DEFAULT = os.path.join(os.environ.get("PACE_MODELS", "models"), "MedPMC-MultiPanelDetect/model.pth.tar")
THRESHOLD = 0.5
EXTS = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".bmp", ".webp"}


def load_detector(path=_DEFAULT, device="cuda"):
    """Checkpoint carries `arch` and `state_dict`; weights are DataParallel-prefixed."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = str(ckpt["arch"])
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    model = timm.create_model(arch, pretrained=False, num_classes=2)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    return model, timm.data.create_transform(**cfg, is_training=False), cfg


def collect(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
        elif p.suffix.lower() == ".txt":
            out += [Path(l.strip()) for l in p.read_text().splitlines() if l.strip()]
        elif p.suffix.lower() in EXTS:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="images, directories, or a .txt list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    images = collect(args.paths)
    model, tf, cfg = load_detector(device=args.device)
    print(f"{len(images)} images | input {cfg.get('input_size')}", flush=True)

    n_multi = 0
    with open(args.out, "w") as fh:
        for i in range(0, len(images), args.batch_size):
            chunk = images[i:i + args.batch_size]
            batch, keep = [], []
            for p in chunk:
                try:
                    batch.append(tf(Image.open(p).convert("RGB")))
                    keep.append(p)
                except Exception as e:
                    fh.write(json.dumps({"image": str(p), "error": str(e)[:80]}) + "\n")
            if not batch:
                continue
            with torch.inference_mode():
                probs = model(torch.stack(batch).to(args.device)).softmax(-1)[:, 1]
            for p, s in zip(keep, probs.tolist()):
                multi = s > THRESHOLD
                n_multi += multi
                fh.write(json.dumps({"image": str(p), "multi_panel": bool(multi),
                                     "score": round(s, 4)}) + "\n")
            print(f"  {min(i+args.batch_size, len(images))}/{len(images)}", flush=True)

    print(f"multi-panel: {n_multi}/{len(images)} ({100*n_multi/max(len(images),1):.0f}%)")


if __name__ == "__main__":
    main()
