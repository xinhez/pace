"""Load panel embeddings and factor labels.

Embeddings are a directory of `<encoder>.npy`, all sharing the row order given by
`panel_ids.json`. Labels are a JSONL with `image_id`, `factor`, `polarity`
("present" or "absent") and a grouping key, `pmcid` by default, so folds can be
made group-disjoint.

The factor set is whatever the labels contain; the encoder set is whatever the
directory holds.
"""
import json
import os
from pathlib import Path

import numpy as np


def available_encoders(emb_dir):
    return sorted(p.stem for p in Path(emb_dir).glob("*.npy"))


def load(emb_dir, labels, masks=None, group_key="pmcid"):
    """Return (panel_ids, factors, Y, Ab, M, groups).

    Y[i, j]  caption affirms factor j for panel i
    Ab[i, j] caption explicitly negates it
    M[i, j]  panel excluded from factor j's negative pool (all False without --masks)
    """
    emb_dir = Path(emb_dir)
    ids = json.load(open(emb_dir / "panel_ids.json"))
    row = {p: i for i, p in enumerate(ids)}

    factors, Y, Ab = set(), None, None
    rows = [json.loads(l) for l in open(labels)]
    factors = sorted({r["factor"] for r in rows})
    idx = {f: j for j, f in enumerate(factors)}

    Y = np.zeros((len(ids), len(factors)), bool)
    Ab = np.zeros_like(Y)
    groups = np.array([""] * len(ids), dtype=object)
    for r in rows:
        i = row.get(r["image_id"])
        if i is None:                      # labelled panel with no embedding
            continue
        j = idx[r["factor"]]
        if r["polarity"] == "present":
            Y[i, j] = True
        elif r["polarity"] == "absent":
            Ab[i, j] = True
        if group_key in r:
            groups[i] = r[group_key]

    M = np.zeros_like(Y)
    if masks:
        by_factor = json.load(open(masks))
        by_factor = by_factor.get("by_coordinate", by_factor)
        for f, panels in by_factor.items():
            if f in idx:
                for p in panels:
                    if p in row:
                        M[row[p], idx[f]] = True

    return ids, factors, Y, Ab, M, groups


def check_pools(Y, M, neg):
    assert not (M & Y).any(), "a masked panel is a positive"
    assert not (neg & M).any(), "a masked panel is in a negative pool"
    assert not (neg & Y).any(), "a positive is in its own negative pool"
    return int(M.sum())
