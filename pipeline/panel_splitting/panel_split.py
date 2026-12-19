"""Panel splitting for multi-panel biomedical figures (MedPMC / YOLOv10).

Migrated from pilot_knowledge-gathering/src/pipeline/panel_split.py. The detection
logic is unchanged; the only difference is that caption information now enters as a
plain list of panel labels instead of the pilot pipeline's CaptionDecomposition
object, so this module has no dependency outside ultralytics + pillow.

The detector returns bounding boxes in original-image pixel coordinates, so no
aspect-ratio-dependent rescaling is needed. Two refinements turn raw detections into
trustworthy panels:

  1. split-or-not gate — keep the figure whole when the caption exposes at most one
     panel label AND the detector finds at most one strong region (guards graphical
     abstracts / schematics / screenshots against spurious splitting).
  2. prune / merge — drop nested and low-confidence boxes, then bound
     over-segmentation with the caption label set as a *soft cap* (never forces a
     count, never invents a box).

Public API:
    load_detector(weights, device)              → model
    split_panels(model, image_path, labels=...) → PanelSplitResult
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from PIL import Image as PILImage

_DEFAULT_WEIGHTS = os.path.join(os.environ.get("PACE_MODELS", "models"), "MedPMC/model.pt")

# Detector thresholds
_DEFAULT_CONF = 0.25    # detection confidence floor
_DEFAULT_IOU = 0.6      # NMS IoU for overlapping detections
_STRONG_CONF = 0.50     # a box at/above this counts as a "strong region" for the gate
_CONTAIN_THRESH = 0.80  # drop a box if >=80% of its area is inside a higher-score box
_MERGE_SLACK = 2        # soft cap = (#caption labels) + slack when labels >= 2
_MIN_SIDE = 10          # ignore degenerate boxes


# ── Output types ──────────────────────────────────────────────────────────────

@dataclass
class PanelInfo:
    label: str            # "A", "B", "1", ...  (empty string = unlabeled)
    bbox: list[int]       # [x1, y1, x2, y2] in original image pixels
    crop_path: str | None # path to saved crop JPG (None if not saved)
    score: float = 0.0    # detector confidence for this panel

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PanelSplitResult:
    panels: list[PanelInfo]
    layout: str           # "single" | "row" | "column" | "grid_RxC" | "irregular"
    n_panels_found: int
    confidence: float     # mean detector score of kept panels
    method: str           # "detector" | "whole_figure"
    error: str | None = None
    raw: list[dict] = field(default_factory=list)  # every detection before prune/gate

    def to_dict(self) -> dict:
        return asdict(self)


# ── Detector loading ────────────────────────────────────────────────────────

def load_detector(weights: str | Path = _DEFAULT_WEIGHTS, device: str = "cpu"):
    """Load the MedPMC YOLOv10 checkpoint via ultralytics.

    The released checkpoint is a full-object (pickled) YOLOv10 model, so
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 is set during load (PyTorch >= 2.6 defaults
    to weights_only=True). Only used for this trusted local checkpoint.
    """
    prev = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights))
    finally:
        if prev is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = prev
    model.to(device)
    return model


# ── Image utilities ───────────────────────────────────────────────────────────

def _load_image(image_path: Path) -> "PILImage.Image":
    from PIL import Image
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _save_crop(img: "PILImage.Image", bbox: list[int], out_path: Path) -> None:
    x1, y1, x2, y2 = bbox
    crop = img.crop((x1, y1, x2, y2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(str(out_path), format="JPEG", quality=92)


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _contained_frac(inner: list[float], outer: list[float]) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a = _area(inner)
    return inter / a if a > 0 else 0.0


def _reading_order(boxes: list[dict], img_h: int) -> tuple[list[dict], list[list[dict]]]:
    """Sort boxes top-to-bottom into rows (y within 5% of image height), then
    left-to-right within each row — the MedPMC panel-ordering convention.
    Returns (ordered_boxes, rows)."""
    if not boxes:
        return [], []
    tol = 0.05 * img_h
    by_top = sorted(boxes, key=lambda b: b["bbox"][1])
    rows: list[list[dict]] = []
    for b in by_top:
        placed = False
        for row in rows:
            if abs(b["bbox"][1] - row[0]["bbox"][1]) <= tol:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    ordered: list[dict] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b["bbox"][0]))
    return ordered, rows


def _classify_layout(rows: list[list[dict]]) -> str:
    n = sum(len(r) for r in rows)
    if n <= 1:
        return "single"
    if len(rows) == 1:
        return "row"
    if all(len(r) == 1 for r in rows):
        return "column"
    widths = {len(r) for r in rows}
    if len(widths) == 1:
        return f"grid_{len(rows)}x{widths.pop()}"
    return "irregular"


# ── Prune / merge ─────────────────────────────────────────────────────────────

def _drop_unions(boxes: list[dict], cover: float = 0.80) -> list[dict]:
    """Drop a box that is mostly tiled by >=2 other boxes — it is those boxes glued
    together, not a panel.

    Runs before `_prune`, deliberately: `_prune` only ever asks whether the
    lower-scoring box sits inside the higher-scoring one, so which of a union and
    its parts survives depends on which happened to score higher — the union is
    kept and duplicates its parts, or it wins and its parts are pruned away. This
    decides it on geometry instead, where the answer does not depend on score.

    A panel with insets also contains boxes, but they cover little of it (measured
    0.23-0.48 of the parent), while unions are near-fully tiled (0.94-1.00), so the
    coverage test separates the two. Summing child areas slightly overestimates
    coverage when panels overlap, which is within a couple of percent for
    near-disjoint panels and not worth exact union-area arithmetic.
    """
    out = []
    for b in boxes:
        inner = [o for o in boxes
                 if o is not b and _contained_frac(o["bbox"], b["bbox"]) >= _CONTAIN_THRESH]
        if len(inner) >= 2 and sum(_area(o["bbox"]) for o in inner) >= cover * _area(b["bbox"]):
            continue
        out.append(b)
    return out


def _prune(boxes: list[dict], n_labels: int) -> list[dict]:
    """Remove nested boxes, then apply a soft cap toward the caption label count.

    `boxes` each carry {"bbox": [...], "score": float}. Higher score wins on
    containment. The soft cap only engages when the caption gives >= 2 labels and
    then keeps (n_labels + slack) top-scoring boxes — it bounds over-segmentation
    without ever forcing an exact count.
    """
    kept: list[dict] = []
    for b in sorted(boxes, key=lambda x: x["score"], reverse=True):
        if any(_contained_frac(b["bbox"], k["bbox"]) >= _CONTAIN_THRESH for k in kept):
            continue
        kept.append(b)
    if n_labels >= 2:
        cap = n_labels + _MERGE_SLACK
        if len(kept) > cap:
            kept = sorted(kept, key=lambda x: x["score"], reverse=True)[:cap]
    return kept


# ── Core split function ───────────────────────────────────────────────────────

def _whole_figure(img, labels, crops_dir, pmcid, fig_id, raw, error=None) -> PanelSplitResult:
    """Keep the figure as a single panel (gate said don't split, or no detections)."""
    w, h = img.size
    crop_path = None
    if crops_dir is not None:
        out_path = Path(crops_dir) / pmcid / f"{fig_id}_whole.jpg"
        try:
            _save_crop(img, [0, 0, w, h], out_path)
            crop_path = str(out_path)
        except Exception:
            pass
    panel = PanelInfo(label=labels[0] if len(labels) == 1 else "",
                      bbox=[0, 0, w, h], crop_path=crop_path, score=0.0)
    return PanelSplitResult(panels=[panel], layout="single", n_panels_found=1,
                            confidence=0.0, method="whole_figure", error=error, raw=raw)


def split_panels(
    model,
    image_path: str | Path,
    labels: Sequence[str] = (),
    crops_dir: Path | None = None,
    pmcid: str = "",
    fig_id: str = "",
    conf: float = _DEFAULT_CONF,
    iou: float = _DEFAULT_IOU,
) -> PanelSplitResult:
    """Detect panels in one figure and return a PanelSplitResult.

    `labels` are the panel letters the caption exposes ("A", "B", ...). They drive
    the soft cap and are assigned positionally to the detected panels. Pass ()
    when no caption is available — detection still runs, nothing is capped.
    """
    path = Path(image_path)
    if not path.exists():
        return PanelSplitResult(panels=[], layout="error", n_panels_found=0,
                                confidence=0.0, method="whole_figure",
                                error="file_not_found")
    try:
        img = _load_image(path)
    except Exception as e:
        return PanelSplitResult(panels=[], layout="error", n_panels_found=0,
                                confidence=0.0, method="whole_figure",
                                error=f"load_error:{type(e).__name__}")

    try:
        # Hand over the RGB-converted image, not the path: given a path ultralytics
        # decodes the file itself and sees the original channel count, so bilevel,
        # greyscale, RGBA and CMYK figures reach a conv layer that requires exactly
        # 3 channels and raise. Same dimensions, so boxes stay in original pixels.
        raw = _detections(model.predict(img, verbose=False, conf=conf, iou=iou)[0])
    except Exception as e:
        return _whole_figure(img, list(labels), crops_dir, pmcid, fig_id, [],
                             error=f"detect_error:{type(e).__name__}:{str(e)[:80]}")

    return _finish(img, raw, labels, crops_dir, pmcid, fig_id)


def _detections(result) -> list[dict]:
    """Ultralytics result -> plain boxes, dropping degenerate ones."""
    out = []
    for b in result.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        if (x2 - x1) < _MIN_SIDE or (y2 - y1) < _MIN_SIDE:
            continue
        out.append({"bbox": [x1, y1, x2, y2], "score": float(b.conf[0])})
    return out


def _finish(img, raw, labels, crops_dir, pmcid, fig_id) -> PanelSplitResult:
    """Gate, prune and order a figure's detections. Shared by the single-image and
    batched paths so both apply identical post-processing."""
    labels = list(labels)
    n_labels = len(labels)
    h = img.size[1]

    # ① drop union boxes first, so the gate and the prune both see panels only.
    boxes = _drop_unions(raw)

    # ② split-or-not gate — conservative: don't split on weak evidence.
    n_strong = sum(1 for b in boxes if b["score"] >= _STRONG_CONF)
    if (n_labels <= 1 and n_strong <= 1) or not boxes:
        return _whole_figure(img, labels, crops_dir, pmcid, fig_id, raw)

    # ③ prune / merge, then order into reading sequence.
    kept = _prune(boxes, n_labels)
    ordered, rows = _reading_order(kept, h)
    layout = _classify_layout(rows)

    # Assign caption labels positionally; extra panels stay unlabeled.
    panels_out: list[PanelInfo] = []
    for idx, b in enumerate(ordered):
        label = labels[idx] if idx < n_labels else ""
        crop_path = None
        if crops_dir is not None:
            safe = re.sub(r"[^\w]", "_", label) if label else f"p{idx + 1}"
            out_path = Path(crops_dir) / pmcid / f"{fig_id}_{safe}.jpg"
            try:
                _save_crop(img, b["bbox"], out_path)
                crop_path = str(out_path)
            except Exception:
                pass
        panels_out.append(PanelInfo(label=label, bbox=b["bbox"],
                                    crop_path=crop_path, score=b["score"]))

    mean_score = sum(p.score for p in panels_out) / len(panels_out)
    return PanelSplitResult(panels=panels_out, layout=layout,
                            n_panels_found=len(panels_out),
                            confidence=round(mean_score, 4), method="detector",
                            raw=raw)


def split_panels_batch(
    model,
    items,
    crops_dir: Path | None = None,
    conf: float = _DEFAULT_CONF,
    iou: float = _DEFAULT_IOU,
    workers: int = 16,
):
    """Detect panels for many figures at once.

    `items` is a list of (image_path, labels, pmcid, fig_id).

    Sending one image at a time leaves the GPU idle waiting on file reads: measured
    11 fig/s serial with overlay writing, 20 fig/s serial without, 48 fig/s batched
    at 32 with 16 decode threads. Post-processing is shared with split_panels via
    _finish, so batching changes throughput and nothing else.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _open(it):
        try:
            return _load_image(Path(it[0]))
        except Exception:
            return None

    with ThreadPoolExecutor(workers) as ex:
        imgs = list(ex.map(_open, items))

    ok = [(i, im) for i, im in enumerate(imgs) if im is not None]
    results: list[PanelSplitResult | None] = [None] * len(items)
    for i, im in enumerate(imgs):
        if im is None:
            results[i] = PanelSplitResult(panels=[], layout="error", n_panels_found=0,
                                          confidence=0.0, method="whole_figure",
                                          error="load_error")
    if ok:
        try:
            # Predict one image at a time on purpose. Passing a list makes
            # ultralytics letterbox the whole batch to one shape, so each image is
            # fed at a different effective resolution than when run alone — that
            # changed 266 of 400 figures in a direct comparison. All our quality
            # measurements were made on per-image inference, so the speedup here
            # comes from parallel decode only, which is provably result-identical.
            preds = [model.predict(im, verbose=False, conf=conf, iou=iou)[0]
                     for _, im in ok]
        except Exception as e:
            preds = None
            for idx, im in ok:
                _, labels, pmcid, fig_id = items[idx]
                results[idx] = _whole_figure(
                    im, list(labels), crops_dir, pmcid, fig_id, [],
                    error=f"detect_error:{type(e).__name__}:{str(e)[:80]}")
        if preds is not None:
            for (idx, im), pred in zip(ok, preds):
                _, labels, pmcid, fig_id = items[idx]
                results[idx] = _finish(im, _detections(pred), labels,
                                       crops_dir, pmcid, fig_id)
    return results
