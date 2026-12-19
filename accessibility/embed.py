"""Embed panel images with an encoder, row-aligned for probing.

    python embed.py --images DATA/images --model hf-hub:MahmoodLab/UNI2-h --out emb/uni_v2.npy
    python embed.py --images DATA/images --model openai/clip-vit-base-patch32 --out emb/clip.npy

Writes the matrix and, beside it, `panel_ids.json` giving its row order. Encoders
already embedded in the released dataset do not need re-running; this is for
benchmarking an encoder of your own.

Nothing is trained: every model runs eval() under inference_mode().
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_encoder(name, device):
    """timm hub reference (`hf-hub:org/model`) or a transformers image model."""
    if name.startswith(("hf-hub:", "timm/")):
        import timm
        from timm.data import resolve_data_config, create_transform
        ref = name if name.startswith("hf-hub:") else f"hf-hub:{name}"
        model = timm.create_model(ref, pretrained=True, num_classes=0)
        tf = create_transform(**resolve_data_config({}, model=model))
        fwd = lambda b: model(b)
    else:
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModel.from_pretrained(name)
        tf = lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0]
        fwd = (lambda b: model.get_image_features(pixel_values=b)) \
            if hasattr(model, "get_image_features") else \
            (lambda b: model(pixel_values=b).last_hidden_state[:, 0])
    return model.eval().to(device), tf, fwd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of <image_id>.png")
    ap.add_argument("--model", required=True, help="timm hub ref or transformers model id")
    ap.add_argument("--out", required=True, help="output .npy path")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    ids = sorted(p.stem for p in Path(a.images).glob("*.png"))
    if not ids:
        ap.error(f"no .png files in {a.images}")
    model, tf, fwd = load_encoder(a.model, a.device)

    out, buf = [], []
    with torch.inference_mode():
        for k, pid in enumerate(ids, 1):
            im = Image.open(Path(a.images) / f"{pid}.png").convert("RGB")
            buf.append(tf(im))
            if len(buf) == a.batch or k == len(ids):
                out.append(fwd(torch.stack(buf).to(a.device)).float().cpu().numpy())
                buf = []
                print(f"\r{k}/{len(ids)}", end="", flush=True)
    print()

    X = np.concatenate(out)
    assert len(X) == len(ids), (len(X), len(ids))
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, X)
    os.replace(tmp, dst)
    json.dump(ids, open(dst.parent / "panel_ids.json", "w"))
    print(f"{dst}  {X.shape}  + panel_ids.json")


if __name__ == "__main__":
    main()
