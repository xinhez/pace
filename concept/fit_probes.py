"""Fit, verify and freeze the 23 factor probes plus the shuffled and random controls.

    python fit_probes.py --encoder midnight12k [--jobs 24]

Literature side only: nothing here reads a TIGER label.

1. Held-out check: article-grouped GroupKFold(5) over pmcid, StandardScaler inside the fold,
   LogisticRegression(C=1, max_iter=2000) per factor on rows not masked for it. Exactly
   accessibility/probe.py::oof. Per-factor AUC must match the stored sweep
   within 0.002, or the script exits before deploying anything.
2. Deployment: scaler on all 11,564 panels, one probe per factor on all eligible panels.
   Scaler and probe are folded into one affine map, so logit = x @ W + b on raw features.
3. Shuffled supervision, seeds 1-5: (label row, mask row) pairs permuted jointly across
   panels, then step 2 repeated. Its held-out AUC is measured the same way as in step 1.
4. Random projections, seeds 1-5: 23 unit Gaussian directions in the deployment scaler's
   standardised space, folded into the same affine form.

Writes <CBM>/TIGER/output/probes/<encoder>/probes.npz and probes.json. Probes are
dataset-independent; the TIGER folder is just where this pilot keeps them.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import CBM, N_DRAWS, PANEL_EMB, SWEEP, dump_json, load_panels, save_npz, sha256

TOL = 0.002


def fit_one(Z, y, keep):
    m = LogisticRegression(max_iter=2000, C=1.0)
    m.fit(Z[keep], y[keep])
    return m.coef_[0].copy(), float(m.intercept_[0]), int(m.n_iter_[0])


def heldout(X, Y, M, groups, jobs):
    """Out-of-fold decision scores, then per-factor AUC on unmasked rows."""
    P = np.full(Y.shape, np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, groups=groups):
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        fits = Parallel(n_jobs=jobs)(delayed(fit_one)(a, Y[tr, j], ~M[tr, j])
                                     for j in range(Y.shape[1]))
        for j, (w, c, _) in enumerate(fits):
            k = ~M[te, j]
            P[te[k], j] = b[k] @ w + c
    return [float(roc_auc_score(Y[~M[:, j], j], P[~M[:, j], j])) for j in range(Y.shape[1])]


def deploy(Z, mu, sd, Y, M, jobs):
    fits = Parallel(n_jobs=jobs)(delayed(fit_one)(Z, Y[:, j], ~M[:, j])
                                 for j in range(Y.shape[1]))
    w = np.stack([f[0] for f in fits], 1)          # (d, 23) in standardised space
    c = np.array([f[1] for f in fits])
    W = w / sd[:, None]                            # fold the scaler in
    b = c - mu @ W
    return W, b, [f[2] for f in fits]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="midnight12k")
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    out = CBM / "TIGER/output/probes" / a.encoder
    if (out / "probes.json").exists():
        print("probes already frozen:", out)
        return
    t0 = time.time()
    recs, factors, Y, M, groups = load_panels()
    embp = PANEL_EMB / f"{a.encoder}.npy"
    X = np.load(embp).astype(np.float64)
    assert X.shape[0] == len(recs)
    print(f"{X.shape} panels x dims, {len(factors)} factors, {len(set(groups))} articles",
          flush=True)

    # 1. held-out verification against the stored sweep
    auc = heldout(X, Y, M, groups, a.jobs)
    stored = json.load(open(SWEEP / f"{a.encoder}.json"))["per_coordinate"]
    diff = {f: abs(auc[j] - stored[f]) for j, f in enumerate(factors)}
    print(f"held-out macro-23 {np.mean(auc):.4f}; max |diff| vs stored "
          f"{max(diff.values()):.5f}  ({time.time()-t0:.0f}s)", flush=True)
    if max(diff.values()) > TOL:
        dump_json({"error": "held-out AUC does not reproduce stored sweep", "auc": auc,
                   "stored": stored, "diff": diff}, out / "HALTED.json")
        sys.exit(1)

    # 2. deployment probes
    sc = StandardScaler().fit(X)
    mu, sd = sc.mean_, sc.scale_
    Z = sc.transform(X)
    W, b, iters = deploy(Z, mu, sd, Y, M, a.jobs)
    print(f"deployed concept probes ({time.time()-t0:.0f}s)", flush=True)

    # 3. shuffled supervision, label and mask rows permuted together
    Ws, bs, shuf_auc = [], [], []
    for s in range(1, N_DRAWS + 1):
        q = np.random.default_rng(s).permutation(len(Y))
        Yq, Mq = Y[q], M[q]
        assert (Yq.sum(0) == Y.sum(0)).all() and (Mq.sum(0) == M.sum(0)).all()
        shuf_auc.append(heldout(X, Yq, Mq, groups, a.jobs))
        w_, b_, _ = deploy(Z, mu, sd, Yq, Mq, a.jobs)
        Ws.append(w_); bs.append(b_)
        print(f"shuffled draw {s}: held-out macro {np.mean(shuf_auc[-1]):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # 4. random projections in standardised space
    Wr, br = [], []
    for s in range(1, N_DRAWS + 1):
        u = np.random.default_rng(1000 + s).standard_normal((X.shape[1], len(factors)))
        u /= np.linalg.norm(u, axis=0, keepdims=True)
        Wr.append(u / sd[:, None]); br.append(-mu @ (u / sd[:, None]))

    # sanity: the folded affine map reproduces the pipeline's own scores
    chk = Z[:500] @ (W * sd[:, None]) + (b + mu @ W)
    assert np.allclose(chk, X[:500] @ W + b, atol=1e-6)

    save_npz(out / "probes.npz", factors=np.array(factors),
             W_concept=W.astype(np.float32), b_concept=b.astype(np.float32),
             W_shuffled=np.stack(Ws).astype(np.float32), b_shuffled=np.stack(bs).astype(np.float32),
             W_random=np.stack(Wr).astype(np.float32), b_random=np.stack(br).astype(np.float32),
             scaler_mean=mu.astype(np.float32), scaler_scale=sd.astype(np.float32))
    dump_json({
        "encoder": a.encoder, "panel_embeddings": str(embp), "panel_embeddings_sha256": sha256(embp),
        "n_panels": len(recs), "factors": factors,
        "positives": dict(zip(factors, Y.sum(0).tolist())),
        "masked": dict(zip(factors, M.sum(0).tolist())),
        "probe": "StandardScaler(all panels) + LogisticRegression(C=1, max_iter=2000) per factor "
                 "on unmasked rows; folded to logit = x @ W + b on raw features",
        "heldout_auc": dict(zip(factors, auc)), "heldout_macro23": float(np.mean(auc)),
        "stored_sweep_auc": {f: stored[f] for f in factors}, "max_abs_diff_vs_stored": max(diff.values()),
        "lbfgs_iterations": dict(zip(factors, iters)),
        "shuffled": {"unit": "panel; (label row, mask row) permuted jointly across all 11,564 panels",
                     "seeds": list(range(1, N_DRAWS + 1)),
                     "heldout_macro23": [float(np.mean(x)) for x in shuf_auc],
                     "heldout_auc": [dict(zip(factors, x)) for x in shuf_auc]},
        "random": {"seeds": [1000 + s for s in range(1, N_DRAWS + 1)],
                   "construction": "23 unit Gaussian directions in the deployment scaler's "
                                   "standardised space"},
        "probes_npz_sha256": sha256(out / "probes.npz"),
        "wall_s": round(time.time() - t0),
    }, out / "probes.json")
    print(f"frozen -> {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
