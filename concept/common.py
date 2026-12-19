"""Shared configuration for the post-hoc CBM study.

Every script takes --dataset and --encoder; adding VisioMel or Virchow2 later means adding a
DATASETS entry (see README), not changing code. Run with
    $PYTHON
"""
import os
from pathlib import Path


def _dir(var):
    v = os.environ.get(var)
    if v is None:
        raise SystemExit(f"set ${var}")
    return Path(v)
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

A = _dir("PACE_WORK")
DATA = _dir("PACE_DATA")
V3 = _dir("PACE_DATASET")
PANEL_EMB = _dir("PACE_PANEL_EMB")
SWEEP = _dir("PACE_PROBE_SWEEP")
CBM = _dir("PACE_CBM")

# The 23 scored morphology factors: the inclusion rule (work/appendixtables/make_tables.py)
DROP = {"histologic_grade", "histologic_type", "tumor_extent_invasion",
        "lepidic_growth", "storiform_architecture"}

N_DRAWS = 5           # shuffled-supervision and random-projection draws
TAIL_Q = 0.90         # upper-tail summary: mean of the top 10% of patches


def tiger_rows():
    """[(slide_id, til_score, group)] for the TIGER wsitils subset."""
    out = []
    for r in csv.DictReader(open(DATA / "raw/TIGER/wsitils/tiger-til-scores-wsitils.csv")):
        i = r["image-id"]
        g = "TCGA" if i.startswith("TC_") else ("S" if i.endswith("S") else
                                               "B" if i.endswith("B") else "?")
        assert g != "?", i
        out.append((i, float(r["tils-score"]), g))
    return out


def tiger_patient(slide_id):
    """TCGA ids carry a patient number; S/B ids carry none, so the slide is its own unit."""
    m = re.match(r"TC_S01_P(\d+)_", slide_id)
    return f"TCGA-P{m.group(1)}" if m else slide_id


DATASETS = {
    "tiger": {
        "rows": tiger_rows,
        "patient": tiger_patient,
        # "<enc>__<tag>" names an alternative probe set (e.g. __coral) on the same features
        "features": lambda enc: A / f"database/embeddings/TIGER/{enc.split('__')[0]}",
        "out": _dir("PACE_CBM") / "TIGER/output",
    },
    # "visiomel": add rows / patient / features / out here when its features are recovered.
}


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(n), b""):
            h.update(b)
    return h.hexdigest()


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist()
                  if isinstance(o, np.ndarray) else float(o))
    os.replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_panels():
    """Labels and masks exactly as accessibility/probe.py::load, restricted
    to the 23 scored factors. Rows align with dataset/panels.jsonl and PANEL_EMB/<enc>.npy."""
    recs = [json.loads(l) for l in open(_dir("PACE_DATASET") / "panels.jsonl")]
    rows = [json.loads(l) for l in open(_dir("PACE_DATASET") / "dataset.jsonl")]
    morph = sorted({r["factor"] for r in rows
                    if not r.get("released_not_scored") and not r["higher_order_task"]})
    higher = sorted({r["factor"] for r in rows
                     if not r.get("released_not_scored") and r["higher_order_task"]})
    assert len(morph) == 25 and len(higher) == 3
    names = morph + higher
    idx = {f: j for j, f in enumerate(names)}
    prow = {r["panel_id"]: i for i, r in enumerate(recs)}
    Y = np.zeros((len(recs), len(names)), bool)
    for r in rows:
        if r["label"] == "present" and r["factor"] in idx:
            Y[prow[r["panel_id"]], idx[r["factor"]]] = True
    M = np.zeros_like(Y)
    for f, panels in json.load(open(_dir("PACE_DATASET") / "masks.json"))["by_coordinate"].items():
        for p in panels:
            if p in prow:
                M[prow[p], idx[f]] = True
    keep = [j for j, f in enumerate(names) if f in morph and f not in DROP]
    factors = [names[j] for j in keep]
    assert len(factors) == 23, len(factors)
    assert not (M & Y).any()
    groups = np.array([r["pmcid"] for r in recs])
    return recs, factors, Y[:, keep], M[:, keep], groups
