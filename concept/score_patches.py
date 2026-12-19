"""Score every patch with the frozen probes and controls; cache per slide.

    python score_patches.py --dataset tiger --encoder midnight12k [--jobs 16]

Per slide <out>/scores/<encoder>/<id>.h5 holds:
  coords   (n, 2)       copied from the feature file
  concept  (n, 23)      frozen probe logits
  shuffled (5, n, 23)   shuffled-supervision probe logits
  random   (5, n, 23)   random-projection scores
and attributes for the factor order, probes.npz SHA-256, feature file path, size and mtime.
Also writes <out>/scores/<encoder>/raw_summaries.npz with the per-slide mean and top-10%
mean of the raw embedding (the B family's fixed summaries), so later steps never re-read the
8 GB of features for those. Resumable: a slide is skipped when its cache exists and records
the same probes hash and patch count.
"""
import argparse
import os
import time

import h5py
import numpy as np
from joblib import Parallel, delayed

from common import CBM, DATASETS, TAIL_Q, dump_json, save_npz, sha256


def tail_mean(x, q=TAIL_Q):
    """Per-column mean of the values at or above the column's q-quantile."""
    k = max(1, int(np.ceil((1 - q) * len(x))))
    return np.sort(x, axis=0)[-k:].mean(0)


def one(sid, fpath, opath, P, psha):
    if opath.exists():
        try:
            with h5py.File(opath, "r") as h:
                if h.attrs["probes_sha256"] == psha and h.attrs["complete"]:
                    return sid, None
        except Exception:
            pass
    with h5py.File(fpath, "r") as h:
        X = h["features"][:].astype(np.float32)
        C = h["coords"][:]
    out = {"concept": X @ P["W_concept"] + P["b_concept"],
           "shuffled": np.stack([X @ P["W_shuffled"][k] + P["b_shuffled"][k]
                                 for k in range(len(P["W_shuffled"]))]),
           "random": np.stack([X @ P["W_random"][k] + P["b_random"][k]
                               for k in range(len(P["W_random"]))])}
    raw = (X.mean(0), tail_mean(X))
    tmp = opath.with_name(opath.name + f".tmp.{os.getpid()}")
    with h5py.File(tmp, "w") as h:
        h.create_dataset("coords", data=C)
        for k, v in out.items():
            h.create_dataset(k, data=v.astype(np.float32))
        h.attrs.update({"slide": sid, "factors": [str(x) for x in P["factors"]], "probes_sha256": psha,
                        "feature_file": str(fpath), "feature_bytes": fpath.stat().st_size,
                        "feature_mtime": fpath.stat().st_mtime, "n_patches": len(X),
                        "complete": True})
    os.replace(tmp, opath)
    return sid, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tiger")
    ap.add_argument("--encoder", default="midnight12k")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    D = DATASETS[a.dataset]
    ppath = CBM / "TIGER/output/probes" / a.encoder / "probes.npz"
    psha = sha256(ppath)
    P = dict(np.load(ppath))
    ids = [r[0] for r in D["rows"]()]
    odir = D["out"] / "scores" / a.encoder
    odir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs)(delayed(one)(sid, D["features"](a.encoder) / f"{sid}.h5",
                                                odir / f"{sid}.h5", P, psha) for sid in ids)
    # raw summaries: recompute any slide that was skipped above (cheap relative to probes)
    raw = dict(res)
    for sid in [s for s, v in raw.items() if v is None]:
        with h5py.File(D["features"](a.encoder) / f"{sid}.h5", "r") as h:
            X = h["features"][:].astype(np.float32)
        raw[sid] = (X.mean(0), tail_mean(X))
    save_npz(odir / "raw_summaries.npz", ids=np.array(ids),
             mean=np.stack([raw[s][0] for s in ids]), tail=np.stack([raw[s][1] for s in ids]))
    dump_json({"dataset": a.dataset, "encoder": a.encoder, "probes": str(ppath),
               "probes_sha256": psha, "n_slides": len(ids), "tail_q": TAIL_Q,
               "complete": True, "wall_s": round(time.time() - t0)},
              odir / "MANIFEST.json")
    print(f"scored {len(ids)} slides in {time.time()-t0:.0f}s -> {odir}")


if __name__ == "__main__":
    main()
