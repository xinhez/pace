"""One-vs-rest logistic probes: is a factor linearly decodable from an encoder?

    python probe.py --embeddings DIR --labels labels.jsonl --out OUT
    python probe.py --embeddings DIR --labels labels.jsonl --out OUT --shuffle

One probe per factor, C=1.0, scored out of fold with StandardScaler fitted inside
each training fold. Folds are group-disjoint by default, grouped on the label file's
`pmcid`, so no article spans the split.

The factor set is whatever the label file contains and the encoder set is whatever
the embeddings directory contains; neither is fixed here.

--masks takes a JSON mapping factor -> panel ids that are neither positives nor
legitimate negatives for that factor. One-vs-rest treats absence of a label as a
negative, so without it such panels are silently scored as negatives. They are
dropped from that factor's training and scoring rows and stay ordinary negatives
elsewhere. Optional: with no mask file nothing is dropped.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from loading import available_encoders, check_pools, load

FOLDS, SEED = 5, 1309


def oof(X, Y, M, splitter):
    P = np.full(Y.shape, np.nan)
    for tr, te in splitter:
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        for j in range(Y.shape[1]):
            ktr, kte = ~M[tr, j], ~M[te, j]
            y = Y[tr, j][ktr]
            if y.sum() < 2 or y.sum() == len(y):
                P[te[kte], j] = 0.5
                continue
            m = LogisticRegression(max_iter=2000, C=1.0).fit(a[ktr], y)
            P[te[kte], j] = m.predict_proba(b[kte])[:, 1]
    return P


def per_coord(Y, M, P, names):
    out, npos = {}, {}
    for j, f in enumerate(names):
        k = ~M[:, j]
        y, p = Y[k, j], P[k, j]
        assert not np.isnan(p).any(), f"{f}: unscored rows"
        npos[f] = int(y.sum())
        out[f] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None
    return out, npos


def boot_ci(Y, M, P, seed, n=200):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y))
        s = []
        for j in range(Y.shape[1]):
            k = ~M[i, j]
            y, p = Y[i, j][k], P[i, j][k]
            if 0 < y.sum() < len(y):
                s.append(roc_auc_score(y, p))
        if s:
            v.append(np.mean(s))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", required=True,
                    help="directory of <encoder>.npy plus panel_ids.json")
    ap.add_argument("--labels", required=True,
                    help="JSONL with image_id, factor, polarity, pmcid")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", help="comma-separated encoders (default: all in --embeddings)")
    ap.add_argument("--masks", help="JSON of factor -> excluded panel ids")
    ap.add_argument("--group-key", default="pmcid", help="label field to group folds on")
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--shuffle", action="store_true",
                    help="permute labels within group: the null")
    ap.add_argument("--shuffle-global", action="store_true",
                    help="permute labels across all panels")
    ap.add_argument("--randomfold", action="store_true",
                    help="panel-level folds instead of group-disjoint")
    a = ap.parse_args()

    models = a.models.split(",") if a.models else available_encoders(a.embeddings)
    if not models:
        ap.error(f"no .npy files in {a.embeddings}")

    ids, names, Y, Ab, M, g = load(a.embeddings, a.labels, a.masks, a.group_key)
    n_masked = check_pools(Y, M, np.zeros_like(Y))
    print(f"{len(ids):,} panels | {len(set(g)):,} groups | {len(names)} factors | "
          f"{Y.sum():,} present | {Ab.sum():,} explicitly absent | {n_masked:,} masked",
          flush=True)

    # Panel-level folds put panels from one article on both sides of the split; they
    # share caption style, stain batch and scanner, so the gap against group-disjoint
    # folds is the leakage that grouping prevents.
    folds = (list(KFold(n_splits=a.folds, shuffle=True, random_state=a.seed).split(Y))
             if a.randomfold else
             list(GroupKFold(n_splits=a.folds).split(Y, groups=g)))

    # Two permutation controls answering different questions. Within-group leaves group
    # structure, class balance and fold assignment untouched, so anything above chance
    # is leakage or a fold bug. Global is the weaker control. A mask always travels with
    # its labels, or a permuted row is scored against another row's negative pool.
    if a.shuffle:
        rng = np.random.default_rng(a.seed)
        Ys, Ms = Y.copy(), M.copy()
        for grp in set(g):
            i = np.where(g == grp)[0]
            q = rng.permutation(i)
            Ys[i], Ms[i] = Y[q], M[q]
        Y, M = Ys, Ms
    elif a.shuffle_global:
        q = np.random.default_rng(a.seed).permutation(len(Y))
        Y, M = Y[q], M[q]

    mode = ("shuffled_within_group" if a.shuffle else
            "shuffled_global" if a.shuffle_global else
            "random_panel_folds" if a.randomfold else "real")
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(models, 1):
        path = d / f"{m}.json"                  # one file per encoder: no clobber
        if path.exists():
            print(f"{m:<30} cached", flush=True)
            continue
        t0 = time.time()
        X = np.load(Path(a.embeddings) / f"{m}.npy")
        if len(X) != len(ids):
            raise SystemExit(f"{m}: {len(X)} rows, panel_ids.json has {len(ids)}")
        X = X.astype(np.float64)
        P = oof(X, Y, M, folds)
        pc, npos = per_coord(Y, M, P, names)
        scored = [v for v in pc.values() if v is not None]
        e = {"encoder": m, "dim": int(X.shape[1]), "n_panels": len(ids),
             "macro_auc": float(np.mean(scored)) if scored else None,
             "n_factors_scored": len(scored),
             "per_factor": pc, "n_pos": npos, "mode": mode,
             "folds": a.folds, "seed": a.seed, "group_key": a.group_key}
        if mode == "real":
            e["ci"] = list(boot_ci(Y, M, P, a.seed))
        tmp = f"{path}.tmp.{os.getpid()}"      # atomic: concurrent writers observed
        with open(tmp, "w") as fh:
            json.dump(e, fh, indent=1)
        os.replace(tmp, path)
        print(f"{m:<30}macro AUC {e['macro_auc']:.3f} over {len(scored)} factors  "
              f"{time.time()-t0:.0f}s ({k}/{len(models)})", flush=True)


if __name__ == "__main__":
    main()
