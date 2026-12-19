"""Run the panel splitter over images; write boxes + overlays.

    python run.py IMAGE_OR_DIR [...] --out OUTDIR [--device cuda:0] [--crops]

Writes OUTDIR/boxes.jsonl (one record per figure) and OUTDIR/overlay/<pmcid>_<fig>.jpg
with the kept panels drawn on, numbered in reading order. Overlays are what a human
looks at to judge whether a split is correct.

Resume-safe: figures already present in boxes.jsonl are skipped, so re-launching
after an interruption continues where it left off.

Must run under the detector venv:
    MPLCONFIGDIR=/tmp/mpl-$USER $PYTHON
"""
import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from panel_split import (load_detector, split_panels_batch,
                         _DEFAULT_CONF, _DEFAULT_IOU)

EXTS = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".bmp", ".webp"}
COLORS = ["#FF0000", "#00CC00", "#0066FF", "#FF8800", "#CC00CC", "#00BBBB",
          "#FFFF00", "#FF66AA", "#8800FF", "#00FF88", "#FF0088", "#88FF00"]
MAX_OVERLAY = 1024   # downscale overlays so a whole batch is quick to page through


def collect(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
        elif p.suffix.lower() == ".txt":
            # a list file, one image path per line — how corpus-scale runs are driven
            out += [Path(l.strip()) for l in p.read_text().splitlines() if l.strip()]
        elif p.suffix.lower() in EXTS:
            out.append(p)
    return out


def done_keys(path):
    """(pmcid, fig_id) pairs already written, so a re-run resumes."""
    if not path.exists():
        return set()
    keys = set()
    with path.open() as f:
        for line in f:
            try:
                r = json.loads(line)
                keys.add((r["pmcid"], r["fig_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


def overlay(img_path, result, out_path):
    """Draw kept panels, numbered in reading order, with their detector scores."""
    img = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(img)
    width = max(3, min(img.size) // 250)
    for i, p in enumerate(result.panels, 1):
        c = COLORS[(i - 1) % len(COLORS)]
        x1, y1, x2, y2 = p.bbox
        d.rectangle([x1, y1, x2, y2], outline=c, width=width)
        tag = f"{i}" + (f" {p.label}" if p.label else "") + f" {p.score:.2f}"
        d.rectangle([x1, y1, x1 + d.textlength(tag) + 8, y1 + 16], fill=c)
        d.text((x1 + 4, y1 + 3), tag, fill="#000000")
    w, h = img.size
    if max(w, h) > MAX_OVERLAY:
        s = MAX_OVERLAY / max(w, h)
        img = img.resize((int(w * s), int(h * s)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="image files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--conf", type=float, default=_DEFAULT_CONF)
    ap.add_argument("--iou", type=float, default=_DEFAULT_IOU)
    ap.add_argument("--crops", action="store_true",
                    help="also save panel crops. At corpus scale this is ~17M files "
                         "and ~850GB; boxes are in original pixels so crop on demand "
                         "from the source instead.")
    ap.add_argument("--overlay", action="store_true",
                    help="write preview JPEGs. Roughly halves throughput "
                         "(20 -> 11 fig/s measured); use for inspection runs only.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16, help="image decode threads")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    boxes_path = out / "boxes.jsonl"
    done = done_keys(boxes_path)

    images = collect(args.paths)
    # figures live at <bucket>/<PMCID>/<file>, so the parent dir is the article id
    todo = [p for p in images if (p.parent.name, p.stem) not in done]
    print(f"{len(images)} images, {len(done)} already done, {len(todo)} to run → {out}",
          flush=True)
    if not todo:
        return

    model = load_detector(device=args.device)
    print(f"detector loaded on {args.device}  batch={args.batch_size}"
          f"  overlays={'on' if args.overlay else 'off'}", flush=True)

    t0 = time.perf_counter()
    n_detector = n_whole = n_err = 0
    done_n = 0
    with boxes_path.open("a") as fh:
        for s in range(0, len(todo), args.batch_size):
            chunk = todo[s:s + args.batch_size]
            items = [(p, (), p.parent.name, p.stem) for p in chunk]
            results = split_panels_batch(
                model, items,
                crops_dir=(out / "crops") if args.crops else None,
                conf=args.conf, iou=args.iou, workers=args.workers)

            for img_path, r in zip(chunk, results):
                pmcid, fig_id = img_path.parent.name, img_path.stem
                if r.error:
                    n_err += 1
                else:
                    n_detector += r.method == "detector"
                    n_whole += r.method == "whole_figure"
                    if args.overlay:
                        overlay(img_path, r, out / "overlay" / f"{pmcid}_{fig_id}.jpg")
                fh.write(json.dumps({"image": str(img_path), "pmcid": pmcid,
                                     "fig_id": fig_id, **r.to_dict()}) + "\n")
            fh.flush()
            done_n += len(chunk)
            rate = done_n / (time.perf_counter() - t0)
            eta = (len(todo) - done_n) / max(rate, 1e-6) / 3600
            print(f"[{done_n}/{len(todo)}] detector={n_detector} whole={n_whole} "
                  f"err={n_err}  {rate:.1f}/s  ETA {eta:.1f}h", flush=True)

    print(f"\ndone: detector={n_detector} whole={n_whole} errors={n_err} "
          f"in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    print(f"boxes: {boxes_path}", flush=True)
    if args.overlay:
        print(f"overlays: {out/'overlay'}", flush=True)


if __name__ == "__main__":
    main()
